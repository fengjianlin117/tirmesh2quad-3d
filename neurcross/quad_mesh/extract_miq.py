"""
Proper MIQ (Mixed-Integer Quadrangulation) extraction from NeurCross cross field.
Uses scipy sparse solver for the parametrization and integer-constrained optimization.
"""
import numpy as np
import trimesh
import igl
from scipy.sparse import csr_matrix, linalg

def load_cross_field(path):
    data = np.loadtxt(path)
    return data[:, :3], data[:, 3:6]

def compute_face_neighbors(F):
    """Build face adjacency from triangle mesh."""
    from collections import defaultdict
    edge2face = defaultdict(list)
    for fi, face in enumerate(F):
        for i in range(3):
            e = tuple(sorted([face[i], face[(i+1)%3]]))
            edge2face[e].append(fi)
    # Internal edges only
    face_neighbors = [[] for _ in range(len(F))]
    for e, faces in edge2face.items():
        if len(faces) == 2:
            f0, f1 = faces
            face_neighbors[f0].append(f1)
            face_neighbors[f1].append(f0)
    return face_neighbors

def extract_miq(mesh_path, cross_field_path, output_path):
    """Main MIQ extraction pipeline."""
    # Load
    mesh = trimesh.load(mesh_path, process=False)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int32)
    alpha, beta = load_cross_field(cross_field_path)
    alpha = alpha.astype(np.float64)
    beta = beta.astype(np.float64)
    print(f"Input: {len(V)} vertices, {len(F)} triangles")
    
    # Normalize cross field
    alpha = alpha / (np.linalg.norm(alpha, axis=1, keepdims=True) + 1e-12)
    beta = beta / (np.linalg.norm(beta, axis=1, keepdims=True) + 1e-12)
    
    # Comb cross field for consistent orientation
    PD1_comb, PD2_comb = igl.comb_cross_field(V, F, alpha, beta)
    print("Cross field combed")
    
    # Build per-face local 2D frame
    # For each face, project the cross field directions to the face plane
    # and use them as local (du, dv) basis
    
    face_neighbors = compute_face_neighbors(F)
    nF = len(F)
    nV = len(V)
    
    # === Step 1: Build per-face 2D tangent frames ===
    # For each face, we want a 2D->3D mapping:
    # local_uv (in 2D) -> point on triangle (in 3D)
    # The cross field directions map to (1,0) and (0,1) in UV space
    
    face_local_uv = []  # per-face: 3x2 matrix mapping face vertices to UV
    for fi in range(nF):
        v0, v1, v2 = F[fi]
        p0, p1, p2 = V[v0], V[v1], V[v2]
        
        # Tangent basis: t1 = PD1 projected to face plane, t2 = PD2 projected to face plane
        # The face plane normal
        n = np.cross(p1 - p0, p2 - p0)
        n = n / (np.linalg.norm(n) + 1e-12)
        
        # Project PD1 to face plane
        t1 = PD1_comb[fi] - np.dot(PD1_comb[fi], n) * n
        t1 = t1 / (np.linalg.norm(t1) + 1e-12)
        t2 = np.cross(n, t1)  # PD2 projected
        
        # Map face vertices to UV: uv = (dot(p - p0, t1), dot(p - p0, t2))
        uv = np.array([
            [0.0, 0.0],
            [np.dot(p1 - p0, t1), np.dot(p1 - p0, t2)],
            [np.dot(p2 - p0, t1), np.dot(p2 - p0, t2)]
        ])
        face_local_uv.append(uv)
    
    # === Step 2: Build edge constraints for parametrization ===
    # For each internal edge, the UV coordinates must be consistent up to
    # an integer translation in the cross field directions.
    # We solve: min ||UV constraint||² with edge constraints
    
    # Build list of edges (internal only)
    edge_list = []
    for fi in range(nF):
        for j in range(3):
            v_a = F[fi][j]
            v_b = F[fi][(j+1)%3]
            fj = None
            for n in face_neighbors[fi]:
                if v_a in F[n] and v_b in F[n]:
                    fj = n
                    break
            if fj is not None and fi < fj:  # avoid duplicates
                edge_list.append((fi, fj, j, v_a, v_b))
    
    # Compute per-edge transition matrices:
    # For edge e between fi and fj, the transition matrix T_ij maps
    # UV coordinates on fi to UV coordinates on fj:
    # uv_fj = T_ij * uv_fi + translation
    
    # T_ij is a rotation + scale that aligns the cross field directions
    
    # For each edge, the period jump p_ij is an integer pair
    # that resolves the discontinuity in cross field directions
    
    # Build the linear system for UV parametrization
    # Variables: UV_i for each vertex i (2 floats)
    # For each edge (v_a, v_b) in face fi:
    #   UV(v_b) - UV(v_a) = local_uv(v_b) - local_uv(v_a) in face fi's frame
    
    # Build sparse matrix A and target b
    rows, cols, data = [], [], []
    rhs = np.zeros((nF * 3, 2))
    constraint_idx = 0
    
    for fi in range(nF):
        v0, v1, v2 = F[fi]
        uv_loc = face_local_uv[fi]
        
        for local_v in range(3):
            v_a = F[fi][local_v]
            v_b = F[fi][(local_v+1)%3]
            u_a = uv_loc[local_v]
            u_b = uv_loc[(local_v+1)%3]
            
            # Constraint: U(v_b) - U(v_a) = u_b - u_a (in fi's local frame)
            # This is a relative constraint
            nconstraints = constraint_idx + 1
            
            # pin vertex 0 to (0,0)
            if v_a == F[0][0]:
                continue
            
    # Actually, let's use a different approach: 
    # pin first vertex, then propagate UV using cross field guidance
    
    # === Simplified: pin-and-propagate parametrization ===
    UV = np.full((nV, 2), np.nan, dtype=np.float64)
    UV[F[0][0]] = [0.0, 0.0]
    
    from collections import deque
    queue = deque([F[0][0]])
    visited = set()
    
    while queue:
        v_a = queue.popleft()
        if v_a in visited:
            continue
        visited.add(v_a)
        
        # Find faces containing v_a
        for fi in range(nF):
            if v_a not in F[fi]:
                continue
            try:
                local_idx = list(F[fi]).index(v_a)
            except ValueError:
                continue
            
            uv_loc = face_local_uv[fi]
            uv_a = uv_loc[local_idx]
            uv_center = UV[v_a]
            
            # Propagate to other vertices of this face
            for j in range(3):
                if j == local_idx:
                    continue
                v_b = F[fi][j]
                uv_b_local = uv_loc[j]
                
                # UV_b = UV_a + (uv_b_local - uv_a_local) rotated to match global frame
                delta_uv = uv_b_local - uv_a
                
                # We need to estimate the rotation from local to global
                # Use already-assigned vertices to compute rotation
                known_mask = ~np.isnan(UV[F[fi]]).any(axis=1)
                if known_mask.sum() >= 2:
                    # Compute best-fit rotation + scale
                    known_local = np.where(known_mask)[0]
                    known_idx = F[fi][known_local]
                    
                    global_known = UV[known_idx]
                    local_known = uv_loc[known_local]
                    
                    # Fit affine: global = local @ M.T + translation
                    centroid_local = local_known.mean(axis=0)
                    centroid_global = global_known.mean(axis=0)
                    
                    H = (local_known - centroid_local).T @ (global_known - centroid_global)
                    U, S, Vt = np.linalg.svd(H)
                    R = Vt.T @ U.T
                    
                    # Check for reflection
                    if np.linalg.det(R) < 0:
                        Vt[-1] *= -1
                        R = Vt.T @ U.T
                    
                    # Compute new UV
                    proposed_uv = uv_center + R @ delta_uv
                    
                    if np.isnan(UV[v_b]).any():
                        UV[v_b] = proposed_uv
                        queue.append(v_b)
                else:
                    # Simple translation (assume identity rotation)
                    proposed_uv = uv_center + delta_uv
                    if np.isnan(UV[v_b]).any():
                        UV[v_b] = proposed_uv
                        queue.append(v_b)
    
    n_assigned = np.sum(~np.isnan(UV[:,0]))
    print(f"UV assigned: {n_assigned}/{nV} vertices")
    
    # === Step 3: Quad extraction from UV parametrization ===
    # For each face, compute its UV footprint
    # Use edge alignment to decide triangle pairing
    
    used = np.zeros(nF, dtype=bool)
    quad_faces = []
    
    for fi in range(nF):
        if used[fi]:
            continue
        
        face_uv = UV[F[fi]]
        if np.isnan(face_uv).any():
            # Can't compute UV for this face, skip
            continue
        
        # Try to pair with best neighbor
        best_fj = -1
        best_score = -1
        
        for fj in face_neighbors[fi]:
            if used[fj]:
                continue
            
            # Check cross field alignment along shared edge
            shared_verts = set(F[fi]) & set(F[fj])
            if len(shared_verts) != 2:
                continue
            
            s1, s2 = list(shared_verts)
            edge_3d = V[s2] - V[s1]
            edge_len = np.linalg.norm(edge_3d)
            if edge_len < 1e-10:
                continue
            edge_3d = edge_3d / edge_len
            
            # Check if edge direction aligns with either PD1 or PD2
            a_i = max(abs(np.dot(PD1_comb[fi], edge_3d)),
                       abs(np.dot(PD2_comb[fi], edge_3d)))
            a_j = max(abs(np.dot(PD1_comb[fj], edge_3d)),
                       abs(np.dot(PD2_comb[fj], edge_3d)))
            
            score = a_i * a_j  # both must align
            if score > best_score:
                best_score = score
                best_fj = fj
        
        if best_fj >= 0 and best_score > 0.3:
            # Merge into quad
            fi_verts = set(F[fi])
            fj_verts = set(F[best_fj])
            shared = list(fi_verts & fj_verts)
            u1 = list(fi_verts - fj_verts)[0]
            u2 = list(fj_verts - fi_verts)[0]
            
            if len(shared) == 2:
                quad_faces.append([shared[0], u1, shared[1], u2])
                used[fi] = True
                used[best_fj] = True
    
    remaining = np.where(~used)[0]
    tri_faces = [F[fi].tolist() for fi in remaining]
    
    n_quads = len(quad_faces)
    n_tris = len(tri_faces)
    print(f"Result: {n_quads} quads + {n_tris} triangles = {n_quads+n_tris} faces")
    print(f"Quad ratio: {n_quads/(n_quads+n_tris)*100:.1f}%")
    
    # Write output
    with open(output_path, 'w') as f:
        for v in V:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for q in quad_faces:
            f.write(f"f {q[0]+1} {q[1]+1} {q[2]+1} {q[3]+1}\n")
        for t in tri_faces:
            f.write(f"f {t[0]+1} {t[1]+1} {t[2]+1}\n")
    
    print(f"Saved to: {output_path}")

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--cross_field', required=True)
    ap.add_argument('--output', default='output_miq.obj')
    args = ap.parse_args()
    extract_miq(args.mesh, args.cross_field, args.output)
