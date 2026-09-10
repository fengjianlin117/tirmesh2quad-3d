// MIQ analytic probe: dump the assembled MIQ system, then optionally solve it.
//
// 动机（待办 §阶段2）：论文式 (1)
//     min_{x,k}  1/2 x^T H x - f^T x     s.t.  A0 x = B0 k + c0
// 与式 (4) 的固定 k0 最小连续修正都无法用高层 igl::copyleft::comiso::miq()
// 观察——那个接口只回 UV/FUV。本程序复刻 run_weak_layout_miq 的前置流程，
// 直接构造 PoissonSolver 并停在整数求解之前，把 MIQ 真实装配出来的
//     H (= Lhs)、f (= rhs)、A (= Constraints，末列是约束 RHS)、c、ids_to_round
// 全部落盘，供 Python 侧解式 (4) 并算 rho_f。
//
// PoissonSolver 的成员与初始化方法在 vendored libigl 里是 public，所以这里
// **不修改第三方源码**，只是换个入口调用它。
//
// Usage:
//   run_miq_probe mesh.obj PD1.txt PD2.txt face_density.txt output_prefix gsize \
//       [hard_feature_edges.txt] [--solve]
//
// 输出（前缀 + 后缀）：
//   _sizes.tsv            n_vert_vars/n_integer_vars/... 等标量
//   _H.tsv                Lhs（稀疏，i j v）
//   _rhs.tsv              rhs
//   _A.tsv                Constraints（稀疏，i j v）
//   _c.tsv                constraints_rhs
//   _ids_to_round.tsv     整数变量下标
//   _Fcut.tsv             割网格的面-顶点表
//   _hard_features.tsv    解析后的 hard feature (face, local_edge, u, v)
//   _X.tsv / _uv.tsv / _fuv.tsv / _WUV.tsv   仅在 --solve 时
//
// 出处说明：前置流程与 run_weak_layout_miq.cpp 保持一致（同样的 combing、
// 同样的 density 缩放、同样的硬特征展开），以保证 dump 出来的系统就是真实
// 后端实际求解的那一个。

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <igl/comb_cross_field.h>
#include <igl/comb_frame_field.h>
#include <igl/compute_frame_field_bisectors.h>
#include <igl/copyleft/comiso/miq.h>  // 引入 miq.cpp：PoissonSolver / VertexIndexing / MeshSystemInfo
#include <igl/cross_field_mismatch.h>
#include <igl/cut_mesh.h>
#include <igl/cut_mesh_from_singularities.h>
#include <igl/find_cross_field_singularities.h>
#include <igl/readOBJ.h>
#include <igl/triangle_triangle_adjacency.h>

using namespace Eigen;
using Edge = std::pair<int, int>;

static Edge canonicalEdge(int a, int b) { return a < b ? Edge(a, b) : Edge(b, a); }

static MatrixXd readDirectionField(const char *path, int faceCount) {
    FILE *file = std::fopen(path, "r");
    if (!file) { std::fprintf(stderr, "ERROR: cannot open %s\n", path); std::exit(2); }
    MatrixXd field = MatrixXd::Zero(faceCount, 3);
    std::vector<bool> seen(faceCount, false);
    char line[4096]; int id; double x, y, z;
    while (std::fgets(line, sizeof(line), file)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if (std::sscanf(line, "%d %lf %lf %lf", &id, &x, &y, &z) != 4 ||
            id < 0 || id >= faceCount || seen[id] || !std::isfinite(x + y + z)) {
            std::fprintf(stderr, "ERROR: invalid/duplicate direction row in %s\n", path);
            std::fclose(file); std::exit(2);
        }
        seen[id] = true; field.row(id) = RowVector3d(x, y, z);
    }
    std::fclose(file);
    for (int face = 0; face < faceCount; ++face)
        if (!seen[face] || field.row(face).norm() <= 1e-12) {
            std::fprintf(stderr, "ERROR: missing/zero direction for face %d in %s\n", face, path);
            std::exit(2);
        }
    return field;
}

static VectorXd readDensity(const char *path, int faceCount) {
    FILE *file = std::fopen(path, "r");
    if (!file) { std::fprintf(stderr, "ERROR: cannot open density %s\n", path); std::exit(2); }
    VectorXd density = VectorXd::Zero(faceCount);
    std::vector<bool> seen(faceCount, false);
    char line[4096]; int sequential = 0;
    while (std::fgets(line, sizeof(line), file)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        int id; double value; char first[256], second[256], extra[256];
        const int tokens = std::sscanf(line, "%255s %255s %255s", first, second, extra);
        char *valueEnd = nullptr;
        if (tokens == 2) {
            char *idEnd = nullptr;
            const long parsedId = std::strtol(first, &idEnd, 10);
            value = std::strtod(second, &valueEnd);
            if (!idEnd || *idEnd || !valueEnd || *valueEnd) {
                std::fprintf(stderr, "ERROR: invalid indexed density row\n"); std::exit(2);
            }
            id = static_cast<int>(parsedId);
            if (id < 0 || id >= faceCount || seen[id]) {
                std::fprintf(stderr, "ERROR: invalid/duplicate density id %d\n", id); std::exit(2);
            }
        } else if (tokens == 1) {
            value = std::strtod(first, &valueEnd);
            if (!valueEnd || *valueEnd) { std::fprintf(stderr, "ERROR: invalid density value\n"); std::exit(2); }
            while (sequential < faceCount && seen[sequential]) ++sequential;
            id = sequential++;
        } else {
            std::fprintf(stderr, "ERROR: invalid density row in %s\n", path); std::exit(2);
        }
        if (id >= faceCount || !std::isfinite(value) || value <= 0.0) {
            std::fprintf(stderr, "ERROR: density must be finite and positive\n"); std::exit(2);
        }
        density(id) = value; seen[id] = true;
    }
    std::fclose(file);
    for (int face = 0; face < faceCount; ++face)
        if (!seen[face]) { std::fprintf(stderr, "ERROR: missing density for face %d\n", face); std::exit(2); }
    return density;
}

static std::set<Edge> loadHardEdges(const char *path, int vertexCount, const MatrixXi &faces) {
    std::set<Edge> meshEdges;
    for (int face = 0; face < faces.rows(); ++face)
        for (int local = 0; local < 3; ++local)
            meshEdges.insert(canonicalEdge(faces(face, local), faces(face, (local + 1) % 3)));
    FILE *file = std::fopen(path, "r");
    if (!file) { std::fprintf(stderr, "ERROR: cannot open hard edges %s\n", path); std::exit(2); }
    std::set<Edge> edges; char line[4096]; int number = 0;
    while (std::fgets(line, sizeof(line), file)) {
        ++number;
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        int a, b; char extra;
        if (std::sscanf(line, "%d %d %c", &a, &b, &extra) != 2 || a < 0 || b < 0 ||
            a >= vertexCount || b >= vertexCount || a == b) {
            std::fprintf(stderr, "ERROR: invalid hard edge at line %d\n", number); std::exit(2);
        }
        Edge edge = canonicalEdge(a, b);
        if (!meshEdges.count(edge) || !edges.insert(edge).second) {
            std::fprintf(stderr, "ERROR: unresolved/duplicate hard edge (%d,%d)\n", edge.first, edge.second);
            std::exit(2);
        }
    }
    std::fclose(file); return edges;
}

static void dumpSparse(const char *path, const SparseMatrix<double> &matrix) {
    FILE *file = std::fopen(path, "w");
    if (!file) { std::fprintf(stderr, "ERROR: cannot write %s\n", path); std::exit(3); }
    std::fprintf(file, "%d %d %d\n", (int)matrix.rows(), (int)matrix.cols(), (int)matrix.nonZeros());
    for (int k = 0; k < matrix.outerSize(); ++k)
        for (SparseMatrix<double>::InnerIterator it(matrix, k); it; ++it)
            std::fprintf(file, "%d %d %.17g\n", (int)it.row(), (int)it.col(), it.value());
    std::fclose(file);
}

static void dumpVector(const char *path, const VectorXd &values) {
    FILE *file = std::fopen(path, "w");
    if (!file) { std::fprintf(stderr, "ERROR: cannot write %s\n", path); std::exit(3); }
    for (int i = 0; i < values.size(); ++i) std::fprintf(file, "%.17g\n", values(i));
    std::fclose(file);
}

static void dumpIndexList(const char *path, const std::vector<int> &values) {
    FILE *file = std::fopen(path, "w");
    if (!file) { std::fprintf(stderr, "ERROR: cannot write %s\n", path); std::exit(3); }
    for (size_t i = 0; i < values.size(); ++i) std::fprintf(file, "%d\n", values[i]);
    std::fclose(file);
}

static void dumpIntMatrix(const char *path, const MatrixXi &matrix) {
    FILE *file = std::fopen(path, "w");
    if (!file) { std::fprintf(stderr, "ERROR: cannot write %s\n", path); std::exit(3); }
    std::fprintf(file, "%d %d\n", (int)matrix.rows(), (int)matrix.cols());
    for (int r = 0; r < matrix.rows(); ++r) {
        for (int c = 0; c < matrix.cols(); ++c) {
            if (c) std::fputc(' ', file);
            std::fprintf(file, "%d", matrix(r, c));
        }
        std::fputc('\n', file);
    }
    std::fclose(file);
}

static void dumpRealMatrix(const char *path, const MatrixXd &matrix) {
    FILE *file = std::fopen(path, "w");
    if (!file) { std::fprintf(stderr, "ERROR: cannot write %s\n", path); std::exit(3); }
    std::fprintf(file, "%d %d\n", (int)matrix.rows(), (int)matrix.cols());
    for (int r = 0; r < matrix.rows(); ++r) {
        for (int c = 0; c < matrix.cols(); ++c) {
            if (c) std::fputc(' ', file);
            std::fprintf(file, "%.17g", matrix(r, c));
        }
        std::fputc('\n', file);
    }
    std::fclose(file);
}

static std::string suffixed(const char *prefix, const char *suffix) {
    return std::string(prefix) + suffix;
}

int main(int argc, char *argv[]) {
    // 第 7 个参数可选（hard edges 或 --solve），第 8 个可选（两者都给的场合）
    if (argc < 7 || argc > 9) {
        std::fprintf(stderr,
            "Usage: run_miq_probe mesh.obj PD1.txt PD2.txt face_density.txt output_prefix gsize "
            "[hard_feature_edges.txt] [--solve]\n");
        return 2;
    }
    const char *hardEdgesPath = nullptr;
    bool solve = false;
    for (int i = 7; i < argc; ++i) {
        if (std::strcmp(argv[i], "--solve") == 0) solve = true;
        else hardEdgesPath = argv[i];
    }

    MatrixXd V; MatrixXi F;
    if (!igl::readOBJ(argv[1], V, F)) { std::fprintf(stderr, "ERROR: failed to read %s\n", argv[1]); return 2; }
    char *end = nullptr; errno = 0; const double gsize = std::strtod(argv[6], &end);
    if (errno || end == argv[6] || *end || !std::isfinite(gsize) || gsize <= 0) {
        std::fprintf(stderr, "ERROR: gsize must be finite and positive\n"); return 2;
    }
    MatrixXd PD1 = readDirectionField(argv[2], F.rows());
    MatrixXd PD2 = readDirectionField(argv[3], F.rows());
    VectorXd density = readDensity(argv[4], F.rows());
    for (int face = 0; face < F.rows(); ++face) {
        const RowVector3d edge1 = V.row(F(face, 1)) - V.row(F(face, 0));
        const RowVector3d edge2 = V.row(F(face, 2)) - V.row(F(face, 0));
        Vector3d normal = edge1.cross(edge2);
        if (normal.norm() <= 1e-12) { std::fprintf(stderr, "ERROR: degenerate face %d\n", face); return 2; }
        normal.normalize(); RowVector3d n = normal.transpose();
        RowVector3d first = PD1.row(face) - PD1.row(face).dot(n) * n;
        if (first.norm() <= 1e-12) { std::fprintf(stderr, "ERROR: invalid PD1 face %d\n", face); return 2; }
        first.normalize(); PD1.row(face) = first;
        PD2.row(face) = normal.cross(first.transpose()).normalized().transpose();
    }

    std::set<Edge> hardEdges;
    std::vector<std::vector<int>> hardFeatures;
    if (hardEdgesPath) {
        hardEdges = loadHardEdges(hardEdgesPath, V.rows(), F);
        for (int face = 0; face < F.rows(); ++face)
            for (int local = 0; local < 3; ++local)
                if (hardEdges.count(canonicalEdge(F(face, local), F(face, (local + 1) % 3))))
                    hardFeatures.push_back({face, local});
    }

    // ---- 与 run_weak_layout_miq 完全一致的前置：combing + density 缩放 ----
    MatrixXd BIS1, BIS2, BIS1c, BIS2c, X1c, X2c;
    Matrix<int, Dynamic, 3> mismatch, seams;
    Matrix<int, Dynamic, 1> singular, singularIndex;
    igl::compute_frame_field_bisectors(V, F, PD1, PD2, BIS1, BIS2);
    igl::comb_cross_field(V, F, BIS1, BIS2, BIS1c, BIS2c);
    igl::cross_field_mismatch(V, F, BIS1c, BIS2c, true, mismatch);
    igl::find_cross_field_singularities(V, F, mismatch, singular, singularIndex);
    igl::cut_mesh_from_singularities(V, F, mismatch, seams);
    igl::comb_frame_field(V, F, PD1, PD2, BIS1c, BIS2c, X1c, X2c);
    for (int face = 0; face < F.rows(); ++face) {
        X1c.row(face) *= density(face);
        X2c.row(face) *= density(face);
    }
    igl::compute_frame_field_bisectors(V, F, X1c, X2c, BIS1, BIS2);
    igl::comb_cross_field(V, F, BIS1, BIS2, BIS1c, BIS2c);
    igl::cross_field_mismatch(V, F, BIS1c, BIS2c, true, mismatch);
    igl::find_cross_field_singularities(V, F, mismatch, singular, singularIndex);
    igl::cut_mesh_from_singularities(V, F, mismatch, seams);

    // ---- 复刻 MIQ_class 的装配路径，但停在 mixedIntegerSolve 之前 ----
    MatrixXd Vcut; MatrixXi Fcut, TT, TTi;
    igl::cut_mesh(V, F, seams, Vcut, Fcut);
    igl::triangle_triangle_adjacency(F, TT, TTi);

    igl::copyleft::comiso::VertexIndexing<MatrixXd, MatrixXi> indexing(
        V, F, Vcut, Fcut, TT, TTi, mismatch, singular, seams);
    indexing.initSeamInfo();

    igl::copyleft::comiso::PoissonSolver<MatrixXd, MatrixXi> solver(
        V, F, Vcut, Fcut, TT, TTi, X1c, X2c, singular, indexing.systemInfo);

    solver.Handle_Stiffness = VectorXd::Constant(F.rows(), 1.0);
    solver.integer_rounding = true;
    solver.ids_to_round.clear();
    solver.clearUserConstraint();
    for (const auto &feature : hardFeatures)
        solver.addSharpEdgeConstraint(feature[0], feature[1]);

    solver.initMatrix();
    solver.buildLaplacianMatrix(gsize);
    solver.buildSeamConstraintsExplicitTranslation();
    solver.buildUserDefinedConstraints();
    solver.fixBlockedVertex();
    solver.addToRoundVertices(std::vector<int>());
    solver.addSingularityRound();

    // ---- 落盘 ----
    const char *prefix = argv[5];
    int nVertVars = (int)solver.n_vert_vars;
    int nIntVars = (int)solver.n_integer_vars;
    int nConstraints = (int)solver.num_constraint_equations;
    int sizeMatrix = (nVertVars + nIntVars) * 2;
    int scalarSize = nVertVars * 2;

    FILE *sizes = std::fopen(suffixed(prefix, "_sizes.tsv").c_str(), "w");
    std::fprintf(sizes,
        "n_vert_vars %d\nn_integer_vars %d\nnum_constraint_equations %d\n"
        "num_cut_constraint %d\nnum_userdefined_constraint %d\nn_fixed_vars %d\n"
        "size_matrix %d\nscalar_size %d\nn_hard_features %d\nn_hard_edges %d\ngsize %.17g\n",
        nVertVars, nIntVars, nConstraints,
        (int)solver.num_cut_constraint, (int)solver.num_userdefined_constraint, (int)solver.n_fixed_vars,
        sizeMatrix, scalarSize, (int)hardFeatures.size(), (int)hardEdges.size(), gsize);
    std::fclose(sizes);

    dumpSparse(suffixed(prefix, "_H.tsv").c_str(), solver.Lhs);
    dumpVector(suffixed(prefix, "_rhs.tsv").c_str(), solver.rhs);
    dumpSparse(suffixed(prefix, "_A.tsv").c_str(), solver.Constraints);
    dumpVector(suffixed(prefix, "_c.tsv").c_str(), solver.constraints_rhs);
    dumpIndexList(suffixed(prefix, "_ids_to_round.tsv").c_str(), solver.ids_to_round);
    dumpIntMatrix(suffixed(prefix, "_Fcut.tsv").c_str(), Fcut);
    // Fcut indexes Vcut (the cut mesh), not the input V: dump Vcut so the Python
    // side can build per-face Jacobians on the cut mesh.
    dumpRealMatrix(suffixed(prefix, "_Vcut.tsv").c_str(), Vcut);
    dumpIntMatrix(suffixed(prefix, "_mismatch.tsv").c_str(), mismatch);
    dumpIntMatrix(suffixed(prefix, "_seams.tsv").c_str(), seams);

    FILE *features = std::fopen(suffixed(prefix, "_hard_features.tsv").c_str(), "w");
    std::fprintf(features, "face_id\tlocal_edge_id\tu\tv\n");
    for (const auto &feature : hardFeatures) {
        Edge edge = canonicalEdge(F(feature[0], feature[1]), F(feature[0], (feature[1] + 1) % 3));
        std::fprintf(features, "%d\t%d\t%d\t%d\n", feature[0], feature[1], edge.first, edge.second);
    }
    std::fclose(features);

    std::fprintf(stdout,
        "PROBE V=%d F=%d gsize=%.9g hard_edges=%zu hard_features=%zu | "
        "n_vert_vars=%d n_integer_vars=%d constraints=%d size_matrix=%d scalar_size=%d\n",
        (int)V.rows(), (int)F.rows(), gsize, hardEdges.size(), hardFeatures.size(),
        nVertVars, nIntVars, nConstraints, sizeMatrix, scalarSize);

    if (solve) {
        solver.mixedIntegerSolve(1.0, false, 5);
        solver.mapCoords();
        FILE *xs = std::fopen(suffixed(prefix, "_X.tsv").c_str(), "w");
        for (size_t i = 0; i < solver.X.size(); ++i) std::fprintf(xs, "%.17g\n", solver.X[i]);
        std::fclose(xs);
        dumpRealMatrix(suffixed(prefix, "_WUV.tsv").c_str(), solver.WUV);
        dumpRealMatrix(suffixed(prefix, "_uv_out.tsv").c_str(), solver.UV_out);
        dumpIntMatrix(suffixed(prefix, "_fuv_out.tsv").c_str(), solver.Fcut);
        std::fprintf(stdout, "PROBE solved: X=%zu WUV=%dx%d\n",
            solver.X.size(), (int)solver.WUV.rows(), (int)solver.WUV.cols());
    }
    std::fflush(stdout);
    return 0;
}
