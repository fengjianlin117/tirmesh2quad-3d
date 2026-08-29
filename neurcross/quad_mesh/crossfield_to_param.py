"""Convert NeurCross cross field to per-vertex UV parametrization, output OBJ with vt lines."""
import numpy as np
import trimesh
import igl
import sys

def main(mesh_path, cross_field_path, output_path):
    mesh = trimesh.load(mesh_path, process=False)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int32)
    
    data = np.loadtxt(cross_field_path)
    alpha = data[:, :3].astype(np.float64)
    beta = data[:, 3:6].astype(np.float64)
    
    # Normalize
    alpha = alpha / (np.linalg.norm(alpha, axis=1, keepdims=True) + 1e-12)
    beta = beta / (np.linalg.norm(beta, axis=1, keepdims=True) + 1e-12)
    
    # Comb cross field
    PD1, PD2 = igl.comb_cross_field(V, F, alpha, beta)
    
    # Build per-face UV frames (face plane projection)
    face_uv = []
    for fi in range(len(F)):
        v0, v1, v2 = F[fi]
        p0, p1, p2 = V[v0], V[v1], V[v2]
        n = np.cross(p1 - p0, p2 - p0)
        n = n / (np.linalg.norm(n) + 1e-12)
        # Project PD1 to face plane
        t1 = PD1[fi] - np.dot(PD1[fi], n) * n
        t1 = t1 / (np.linalg.norm(t1) + 1e-12)
        t2 = np.cross(n, t1)
        # UV coords for 3 vertices
        uv = np.array([
            [0.0, 0.0],
            [np.dot(p1 - p0, t1), np.dot(p1 - p0, t2)],
            [np.dot(p2 - p0, t1), np.dot(p2 - p0, t2)]
        ])
        face_uv.append(uv)
    
    # Write OBJ with vt (texture coords) and per-face UV indices
    with open(output_path, 'w') as f:
        # Write vertices
        f.write(f"# Vertices: {len(V)}\n")
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        
        # Write unique UV coordinates (one per vertex per face for simplicity)
        # For each face, assign 3 UV entries
        uv_idx = 1
        for fi in range(len(F)):
            uv = face_uv[fi]
            for j in range(3):
                f.write(f"vt {uv[j][0]:.6f} {uv[j][1]:.6f}\n")
        
        # Write faces with UV indices
        uv_idx = 1
        for fi in range(len(F)):
            v0, v1, v2 = F[fi]
            # OBJ face format: f v1/vt1 v2/vt2 v3/vt3
            f.write(f"f {v0+1}/{uv_idx} {v1+1}/{uv_idx+1} {v2+1}/{uv_idx+2}\n")
            uv_idx += 3
    
    print(f"Parametrized mesh written to {output_path}")
    print(f"  Vertices: {len(V)}, Faces: {len(F)}, UV coords: {uv_idx-1}")

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--cross_field', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    main(args.mesh, args.cross_field, args.output)
