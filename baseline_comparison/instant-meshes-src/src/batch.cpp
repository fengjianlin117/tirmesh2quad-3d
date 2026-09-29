/*
    batch.cpp -- command line interface to Instant Meshes

    This file is part of the implementation of

        Instant Field-Aligned Meshes
        Wenzel Jakob, Daniele Panozzo, Marco Tarini, and Olga Sorkine-Hornung
        In ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2015)

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#include "batch.h"
#include "meshio.h"
#include "dedge.h"
#include "subdivide.h"
#include "meshstats.h"
#include "hierarchy.h"
#include "field.h"
#include "normal.h"
#include "extract.h"
#include "bvh.h"

#include <fstream>
#include <sstream>

// Read an external per-face direction field (rows: face_idx dirx diry dirz)
// into a per-face vector indexed by face.  Faces without a row keep a zero
// vector and are skipped during injection.
static std::vector<Vector3f> read_face_field(const std::string &path,
                                             uint32_t nfaces) {
    std::vector<Vector3f> face_dir(nfaces, Vector3f::Zero());
    std::ifstream is(path.c_str());
    if (!is.is_open())
        throw std::runtime_error("read_face_field: cannot open " + path);
    std::string line;
    size_t loaded = 0;
    while (std::getline(is, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream ss(line);
        uint32_t fidx;
        Float dx, dy, dz;
        if (!(ss >> fidx >> dx >> dy >> dz))
            continue;
        if (fidx >= nfaces)
            continue;
        Vector3f d(dx, dy, dz);
        Float nrm = d.norm();
        if (nrm < 1e-12f)
            continue;
        d /= nrm;
        face_dir[fidx] = d;
        ++loaded;
    }
    if (loaded == 0)
        throw std::runtime_error("read_face_field: no valid direction rows in " + path);
    return face_dir;
}

// Inject a per-face direction field as vertex constraints for the orientation
// optimizer.  This lets Instant Meshes trace an externally-supplied field
// (e.g. NeurCross) instead of computing its own.  The per-face directions are
// averaged onto vertices using the same 4-RoSy compatibility functor the
// solver itself uses.  Face directions must already be aligned to the current
// (possibly subdivided) face list -- callers that subdivide must propagate the
// field through subdivide() first.
static void inject_face_field(const std::vector<Vector3f> &face_dir,
                              MultiResolutionHierarchy &mRes) {
    const MatrixXu &F = mRes.F();
    const MatrixXf &V = mRes.V(0);
    const MatrixXf &N = mRes.N(0);
    const uint32_t nfaces = (uint32_t) F.cols();
    const uint32_t nverts = (uint32_t) V.cols();

    std::vector<Vector3f> face_normal(nfaces, Vector3f::Zero());
    for (uint32_t f = 0; f < nfaces; ++f) {
        Vector3f p0 = V.col(F(0, f)), p1 = V.col(F(1, f)), p2 = V.col(F(2, f));
        Vector3f n = (p1 - p0).cross(p2 - p0);
        Float nrm = n.norm();
        if (nrm > 1e-12f)
            face_normal[f] = n / nrm;
        else
            face_normal[f] = N.col(F(0, f));
    }

    // Accumulate face directions onto vertices.  We align each adjacent face
    // direction to the first one seen for that vertex using the extrinsic 4-RoSy
    // functor, then average, then project onto the tangent plane of the vertex
    // normal.
    std::vector<Vector3f> vsum(nverts, Vector3f::Zero());
    std::vector<uint32_t> vcount(nverts, 0);
    for (uint32_t f = 0; f < nfaces; ++f) {
        const Vector3f &d = face_dir[f];
        if (d.squaredNorm() == 0.0f)
            continue;
        const Vector3f &n = face_normal[f];
        for (int k = 0; k < 3; ++k) {
            uint32_t v = F(k, f);
            if (vcount[v] == 0) {
                vsum[v] = d;
            } else {
                // Align d to the running reference direction vsum[v].
                std::pair<Vector3f, Vector3f> r =
                    compat_orientation_extrinsic_4(vsum[v].normalized(), N.col(v), d, n);
                vsum[v] += r.second;
            }
            ++vcount[v];
        }
    }

    // Write the constraints.  CQw == 1 means a strong constraint that the
    // orientation solver holds on to.
    MatrixXf &CQ = mRes.CQ(0);
    VectorXf &CQw = mRes.CQw(0);
    size_t injected_verts = 0;
    for (uint32_t v = 0; v < nverts; ++v) {
        if (vcount[v] == 0)
            continue;
        Vector3f dir = vsum[v];
        Vector3f n = N.col(v);
        dir -= n * n.dot(dir);
        Float nrm = dir.norm();
        if (nrm < 1e-12f)
            continue;
        dir /= nrm;
        CQ.col(v) = dir;
        CQw[v] = 1.0f;
        ++injected_verts;
    }

    std::cout << "Injected external field onto " << injected_verts
              << " vertices." << std::endl;
}

void batch_process(const std::string &input, const std::string &output,
                   int rosy, int posy, Float scale, int face_count,
                   int vertex_count, Float creaseAngle, bool extrinsic,
                   bool align_to_boundaries, int smooth_iter, int knn_points,
                   bool pure_quad, bool deterministic,
                   const std::string &field) {
    cout << endl;
    cout << "Running in batch mode:" << endl;
    cout << "   Input file             = " << input << endl;
    cout << "   Output file            = " << output << endl;
    cout << "   Rotation symmetry type = " << rosy << endl;
    cout << "   Position symmetry type = " << (posy==3?6:posy) << endl;
    cout << "   Crease angle threshold = ";
    if (creaseAngle > 0)
        cout << creaseAngle << endl;
    else
        cout << "disabled" << endl;
    cout << "   Extrinsic mode         = " << (extrinsic ? "enabled" : "disabled") << endl;
    cout << "   Align to boundaries    = " << (align_to_boundaries ? "yes" : "no") << endl;
    cout << "   kNN points             = " << knn_points << " (only applies to point clouds)"<< endl;
    cout << "   Fully deterministic    = " << (deterministic ? "yes" : "no") << endl;
    if (posy == 4)
        cout << "   Output mode            = " << (pure_quad ? "pure quad mesh" : "quad-dominant mesh") << endl;
    cout << endl;

    MatrixXu F;
    MatrixXf V, N;
    VectorXf A;
    std::set<uint32_t> crease_in, crease_out;
    BVH *bvh = nullptr;
    AdjacencyMatrix adj = nullptr;

    /* Load the input mesh */
    load_mesh_or_pointcloud(input, F, V, N);

    bool pointcloud = F.size() == 0;

    Timer<> timer;
    MeshStats stats = compute_mesh_stats(F, V, deterministic);

    if (pointcloud) {
        bvh = new BVH(&F, &V, &N, stats.mAABB);
        bvh->build();
        adj = generate_adjacency_matrix_pointcloud(V, N, bvh, stats, knn_points, deterministic);
        A.resize(V.cols());
        A.setConstant(1.0f);
    }

    if (scale < 0 && vertex_count < 0 && face_count < 0) {
        cout << "No target vertex count/face count/scale argument provided. "
                "Setting to the default of 1/16 * input vertex count." << endl;
        vertex_count = V.cols() / 16;
    }

    if (scale > 0) {
        Float face_area = posy == 4 ? (scale*scale) : (std::sqrt(3.f)/4.f*scale*scale);
        face_count = stats.mSurfaceArea / face_area;
        vertex_count = posy == 4 ? face_count : (face_count / 2);
    } else if (face_count > 0) {
        Float face_area = stats.mSurfaceArea / face_count;
        vertex_count = posy == 4 ? face_count : (face_count / 2);
        scale = posy == 4 ? std::sqrt(face_area) : (2*std::sqrt(face_area * std::sqrt(1.f/3.f)));
    } else if (vertex_count > 0) {
        face_count = posy == 4 ? vertex_count : (vertex_count * 2);
        Float face_area = stats.mSurfaceArea / face_count;
        scale = posy == 4 ? std::sqrt(face_area) : (2*std::sqrt(face_area * std::sqrt(1.f/3.f)));
    }

    cout << "Output mesh goals (approximate)" << endl;
    cout << "   Vertex count           = " << vertex_count << endl;
    cout << "   Face count             = " << face_count << endl;
    cout << "   Edge length            = " << scale << endl;

    MultiResolutionHierarchy mRes;

    /* Read the external field (if any) *before* subdividing so it is indexed
     * by the input mesh's face list.  subdivide() propagates it to the new
     * faces, keeping it aligned with the (possibly refined) geometry. */
    std::vector<Vector3f> face_field;
    if (!field.empty() && !pointcloud)
        face_field = read_face_field(field, (uint32_t) F.cols());

    if (!pointcloud) {
        VectorXu V2E, E2E;
        VectorXb boundary, nonManifold;
        if (stats.mMaximumEdgeLength*2 > scale || stats.mMaximumEdgeLength > stats.mAverageEdgeLength * 2) {
            cout << "Input mesh is too coarse for the desired output edge length "
                    "(max input mesh edge length=" << stats.mMaximumEdgeLength
                 << "), subdividing .." << endl;
            build_dedge(F, V, V2E, E2E, boundary, nonManifold);
            subdivide(F, V, V2E, E2E, boundary, nonManifold,
                      std::min(scale/2, (Float) stats.mAverageEdgeLength*2),
                      deterministic, ProgressCallback(),
                      face_field.empty() ? nullptr : &face_field);
        }

        /* Compute a directed edge data structure */
        build_dedge(F, V, V2E, E2E, boundary, nonManifold);

        /* Compute adjacency matrix */
        adj = generate_adjacency_matrix_uniform(F, V2E, E2E, nonManifold);

        /* Compute vertex/crease normals */
        if (creaseAngle >= 0)
            generate_crease_normals(F, V, V2E, E2E, boundary, nonManifold, creaseAngle, N, crease_in);
        else
            generate_smooth_normals(F, V, V2E, E2E, nonManifold, N);

        /* Compute dual vertex areas */
        compute_dual_vertex_areas(F, V, V2E, E2E, nonManifold, A);

        mRes.setE2E(std::move(E2E));
    }

    /* Build multi-resolution hierarrchy */
    mRes.setAdj(std::move(adj));
    mRes.setF(std::move(F));
    mRes.setV(std::move(V));
    mRes.setA(std::move(A));
    mRes.setN(std::move(N));
    mRes.setScale(scale);
    mRes.build(deterministic);
    mRes.resetSolution();

    if (!field.empty() && !pointcloud) {
        mRes.clearConstraints();
        inject_face_field(face_field, mRes);
        mRes.propagateConstraints(rosy, posy);
    }

    if (align_to_boundaries && !pointcloud) {
        mRes.clearConstraints();
        for (uint32_t i=0; i<3*mRes.F().cols(); ++i) {
            if (mRes.E2E()[i] == INVALID) {
                uint32_t i0 = mRes.F()(i%3, i/3);
                uint32_t i1 = mRes.F()((i+1)%3, i/3);
                Vector3f p0 = mRes.V().col(i0), p1 = mRes.V().col(i1);
                Vector3f edge = p1-p0;
                if (edge.squaredNorm() > 0) {
                    edge.normalize();
                    mRes.CO().col(i0) = p0;
                    mRes.CO().col(i1) = p1;
                    mRes.CQ().col(i0) = mRes.CQ().col(i1) = edge;
                    mRes.CQw()[i0] = mRes.CQw()[i1] = mRes.COw()[i0] =
                        mRes.COw()[i1] = 1.0f;
                }
            }
        }
        mRes.propagateConstraints(rosy, posy);
    }

    if (bvh) {
        bvh->setData(&mRes.F(), &mRes.V(), &mRes.N());
    } else if (smooth_iter > 0) {
        bvh = new BVH(&mRes.F(), &mRes.V(), &mRes.N(), stats.mAABB);
        bvh->build();
    }

    cout << "Preprocessing is done. (total time excluding file I/O: "
         << timeString(timer.reset()) << ")" << endl;

    Optimizer optimizer(mRes, false);
    optimizer.setRoSy(rosy);
    optimizer.setPoSy(posy);
    optimizer.setExtrinsic(extrinsic);

    cout << "Optimizing orientation field .. ";
    cout.flush();
    optimizer.optimizeOrientations(-1);
    optimizer.notify();
    optimizer.wait();
    cout << "done. (took " << timeString(timer.reset()) << ")" << endl;

    std::map<uint32_t, uint32_t> sing;
    compute_orientation_singularities(mRes, sing, extrinsic, rosy);
    cout << "Orientation field has " << sing.size() << " singularities." << endl;
    timer.reset();

    cout << "Optimizing position field .. ";
    cout.flush();
    optimizer.optimizePositions(-1);
    optimizer.notify();
    optimizer.wait();
    cout << "done. (took " << timeString(timer.reset()) << ")" << endl;
    
    //std::map<uint32_t, Vector2i> pos_sing;
    //compute_position_singularities(mRes, sing, pos_sing, extrinsic, rosy, posy);
    //cout << "Position field has " << pos_sing.size() << " singularities." << endl;
    //timer.reset();

    optimizer.shutdown();

    MatrixXf O_extr, N_extr, Nf_extr;
    std::vector<std::vector<TaggedLink>> adj_extr;
    extract_graph(mRes, extrinsic, rosy, posy, adj_extr, O_extr, N_extr,
                  crease_in, crease_out, deterministic);

    MatrixXu F_extr;
    extract_faces(adj_extr, O_extr, N_extr, Nf_extr, F_extr, posy,
            mRes.scale(), crease_out, true, pure_quad, bvh, smooth_iter);
    cout << "Extraction is done. (total time: " << timeString(timer.reset()) << ")" << endl;

    write_mesh(output, F_extr, O_extr, MatrixXf(), Nf_extr);
    if (bvh)
        delete bvh;
}
