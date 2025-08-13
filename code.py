import numpy as np
import open3d as o3d
import zlib
import sqlite3
import struct
from sklearn.decomposition import PCA
from scipy.spatial import ConvexHull
from collections import defaultdict
from scipy.optimize import least_squares
from sklearn.cluster import AgglomerativeClustering

# === Configuration ===
DB3_PATH = "depth.db3"

# Camera intrinsics (standard Kinect, will adjust cx/cy dynamically)
FX = FY = 525.0
CX = 319.5
CY = 239.5

# Depth filtering and RANSAC parameters
MIN_DEPTH = 0.3
MAX_DEPTH = 2.0
MIN_AREA = 0.01
RANSAC_DISTANCE_THRESHOLD = 0.01

def extract_resolution_and_intrinsics():
    """Extract image resolution and compute camera intrinsic center."""
    conn = sqlite3.connect(DB3_PATH)
    cursor = conn.cursor()

    # Locate depth topic
    cursor.execute("SELECT id, name FROM topics")
    for tid, name in cursor.fetchall():
        if "depth" in name.lower():
            topic_id = tid
            break
    else:
        raise Exception("No depth topic found.")

    # Extract first message from topic
    cursor.execute("SELECT data FROM messages WHERE topic_id = ? LIMIT 1", (topic_id,))
    row = cursor.fetchone()
    if not row:
        raise Exception("No message found.")

    raw_bytes = row[0][4:]  # Skip CDR header
    offset = 8
    frame_id_len = struct.unpack_from('<I', raw_bytes, offset)[0]
    offset += 4 + frame_id_len
    if offset % 4 != 0:
        offset += (4 - offset % 4)

    height, width = struct.unpack_from('<II', raw_bytes, offset)
    print(f"Depth Image Resolution: {width} x {height}")

    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    return width, height, FX, FY, cx, cy


class CuboidAnalyzer:
    def __init__(self, width, height, fx, fy, cx, cy):
        self.normals = []
        self.areas = []
        self.timestamps = []
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy

    def parse_image(self, raw_bytes):
        """Extract and decompress the depth image from raw ROS message bytes."""
        header_offset = 12 + 4 * 4 + 4 * 2 + 8  # Skip ROS Image header
        data = raw_bytes[header_offset:]
        try:
            decompressed = zlib.decompress(data)
        except zlib.error:
            decompressed = data

        depth = np.frombuffer(decompressed, dtype=np.uint16)
        expected_size = self.width * self.height
        depth = depth[:expected_size]
        return depth.reshape((self.height, self.width)) / 1000.0  # mm to meters

    def depth_to_pointcloud(self, depth_img):
        """Convert a depth image into a 3D point cloud."""
        h, w = depth_img.shape
        i, j = np.meshgrid(np.arange(w), np.arange(h))
        valid = (depth_img > MIN_DEPTH) & (depth_img < MAX_DEPTH)

        z = depth_img[valid]
        x = (i[valid] - self.cx) * z / self.fx
        y = (j[valid] - self.cy) * z / self.fy

        return np.column_stack((x, y, z))

    @staticmethod
    def fit_plane_ransac(points):
        """Fit a plane to 3D points using RANSAC."""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=RANSAC_DISTANCE_THRESHOLD,
            ransac_n=3,
            num_iterations=1000
        )
        a, b, c, _ = plane_model
        normal = np.array([a, b, c])
        normal /= np.linalg.norm(normal)
        return normal, points[inliers]

    @staticmethod
    def compute_convex_hull_area(points):
        """Compute area of a 2D convex hull projected from 3D points."""
        if len(points) < 3:
            return 0.0
        try:
            projected = PCA(n_components=2).fit_transform(points)
            hull = ConvexHull(projected)
            return hull.area
        except Exception:
            return 0.0

    @staticmethod
    def angle_with_camera(normal):
        """Calculate angle between normal and camera Z-axis."""
        z_axis = np.array([0, 0, 1])
        cos_theta = np.clip(np.dot(normal, z_axis), -1.0, 1.0)
        return np.degrees(np.arccos(cos_theta))

    def cluster_normals(self, normals):
        """Cluster normals into 3 dominant face directions using cosine similarity."""
        if len(normals) < 3:
            return normals

        clustering = AgglomerativeClustering(n_clusters=3, metric='cosine', linkage='complete')
        labels = clustering.fit_predict(normals)

        clusters = defaultdict(list)
        for label, normal in zip(labels, normals):
            clusters[label].append(normal)

        face_normals = []
        for group in clusters.values():
            mean_normal = np.mean(group, axis=0)
            face_normals.append(mean_normal / np.linalg.norm(mean_normal))

        return face_normals

    @staticmethod
    def estimate_rotation_axis(face_normals):
        """Estimate axis of rotation by minimizing dot product with normals."""
        def residuals(axis, normals):
            axis = axis / np.linalg.norm(axis)
            return [np.dot(axis, n) for n in normals]

        initial_axis = np.cross(face_normals[0], face_normals[1])
        result = least_squares(residuals, initial_axis, args=(face_normals,))
        return result.x / np.linalg.norm(result.x)

    def process_frame(self, frame_data, frame_id):
        """Process a single frame: extract normal, area, and angle to camera."""
        try:
            depth_img = self.parse_image(frame_data)
            points = self.depth_to_pointcloud(depth_img)

            if len(points) < 100:
                return None, None, None, "Not enough valid points"

            normal, inlier_pts = self.fit_plane_ransac(points)

            inlier_ratio = len(inlier_pts) / len(points)
            if inlier_ratio > 0.9:
                return None, None, None, "Likely background plane"

            if np.dot(normal, np.array([0, 0, 1])) < 0:
                normal = -normal

            area = self.compute_convex_hull_area(inlier_pts)
            if area < MIN_AREA:
                return None, None, None, "Area too small"

            angle = self.angle_with_camera(normal)
            return angle, area, normal, None

        except Exception as e:
            return None, None, None, str(e)

    def analyze_rotation_axis(self):
        """Estimate the cuboid's axis of rotation from accumulated normals."""
        if len(self.normals) < 3:
            raise ValueError("Insufficient data for rotation axis estimation")

        try:
            face_normals = self.cluster_normals(self.normals)
        except Exception:
            top_indices = np.argsort(self.areas)[-3:]
            face_normals = [self.normals[i] for i in top_indices]

        return self.estimate_rotation_axis(face_normals)


def main():
    # Dynamically extract image resolution and intrinsics
    width, height, fx, fy, cx, cy = extract_resolution_and_intrinsics()
    analyzer = CuboidAnalyzer(width, height, fx, fy, cx, cy)

    # Connect to depth topic and stream messages
    conn = sqlite3.connect(DB3_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM topics WHERE name='/depth'")
    topic_id = cursor.fetchone()[0]
    cursor.execute("SELECT data FROM messages WHERE topic_id = ?", (topic_id,))

    # CSV output for frame-wise normal/area/angle info
    with open("output_table.csv", "w") as f:
        f.write("Frame,Normal Angle (deg),Visible Area (m^2),Notes\n")
        for frame_id, (frame_data,) in enumerate(cursor):
            angle, area, normal, note = analyzer.process_frame(frame_data, frame_id)

            if angle is not None:
                analyzer.normals.append(normal)
                analyzer.areas.append(area)
                analyzer.timestamps.append(frame_id)
                f.write(f"{frame_id},{angle:.2f},{area:.4f},\n")
                print(f"Frame {frame_id}: Angle={angle:.2f}°, Area={area:.4f}m²")
            else:
                f.write(f"{frame_id},NaN,NaN,{note}\n")
                print(f"Frame {frame_id}: Skipped - {note}")

    # Estimate final rotation axis after processing all frames
    try:
        rotation_axis = analyzer.analyze_rotation_axis()
        with open("rotation_axis.txt", "w") as f:
            f.write(f"{rotation_axis[0]:.6f}, {rotation_axis[1]:.6f}, {rotation_axis[2]:.6f}\n")
        print(f"Estimated rotation axis: {rotation_axis}")
    except Exception as e:
        print(f"Failed to estimate rotation axis: {str(e)}")


if __name__ == "__main__":
    main()
