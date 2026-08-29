#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <set>
#include <string>
#include <cstring>
#include <Eigen/Core>
#include <igl/copyleft/comiso/miq.h>
#include <igl/readOBJ.h>
#include <igl/comb_cross_field.h>
#include <igl/comb_frame_field.h>
#include <igl/compute_frame_field_bisectors.h>
#include <igl/cross_field_mismatch.h>
#include <igl/cut_mesh_from_singularities.h>
#include <igl/find_cross_field_singularities.h>
#include <igl/sharp_edges.h>
#include <igl/PI.h>
using namespace Eigen;

int main(int argc, char *argv[]) {
    if(argc < 6) {
        fprintf(stderr, "Usage: run_miq_from_field_full input.obj PD1.txt PD2.txt output_prefix gradient_size [mode=2] [feature_angle_deg=30] [miq_iter=5] [direct_round=0] [structural_edges=-]\n");
        fprintf(stderr, "  mode 0=simple 1=std_full 2=recomp_full 3=hard_features 4=hard_features+feature_seams 5=feature_seams\n");
        return 1;
    }
    // 1. Read mesh
    MatrixXd V; MatrixXi F;
    if(!igl::readOBJ(argv[1], V, F)) {
        fprintf(stderr, "ERROR: Failed to read OBJ %s\n", argv[1]); return 1;
    }
    int nV = V.rows(), nF = F.rows();
    double gSize = atof(argv[5]);
    int mode = (argc > 6) ? atoi(argv[6]) : 2;
    double featureAngleDeg = (argc > 7) ? atof(argv[7]) : ((mode >= 3) ? 41.0 : 30.0);
    int miqIter = (argc > 8) ? atoi(argv[8]) : ((mode >= 3) ? 0 : 5);
    bool directRound = (argc > 9) ? (atoi(argv[9]) != 0) : false;
    const char *structuralEdges = (argc > 10) ? argv[10] : "-";
    bool useExternalEdges = (strcmp(structuralEdges, "-") != 0);
    fprintf(stdout, "V=%d F=%d gSize=%.1f\n", nV, nF, gSize);
    fflush(stdout);

    // 2. Read PD1/PD2 per-face direction fields
    auto readPD = [](const char *path, int rows) -> MatrixXd {
        FILE *fp = fopen(path, "r");
        if(!fp) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
        MatrixXd M = MatrixXd::Zero(rows, 3);
        char line[4096]; int maxId = -1;
        while(fgets(line, sizeof(line), fp)) {
            if(line[0]=='\0'||line[0]=='#') continue;
            int id; double x,y,z;
            if(sscanf(line,"%d %lf %lf %lf",&id,&x,&y,&z)>=4) {
                if(id>=0 && id<rows) { M.row(id)=RowVector3d(x,y,z); if(id>maxId)maxId=id; }
            }
        }
        fclose(fp);
        int zeroRows=0;
        for(int i=0;i<rows;i++) if(M.row(i).norm()<1e-12) zeroRows++;
        fprintf(stdout,"  %s: max_id=%d, zero_rows=%d\n",path,maxId,zeroRows);
        return M;
    };

    MatrixXd PD1 = readPD(argv[2], nF);
    MatrixXd PD2 = readPD(argv[3], nF);

    // 3. Normalize + statistics
    double dotSum=0, dotMax=0;
    for(int i=0;i<nF;i++) {
        double n1=PD1.row(i).norm(); if(n1>1e-12) PD1.row(i)/=n1; else PD1.row(i)=RowVector3d(1,0,0);
        double n2=PD2.row(i).norm(); if(n2>1e-12) PD2.row(i)/=n2; else PD2.row(i)=RowVector3d(0,1,0);
        double d=fabs(PD1.row(i).dot(PD2.row(i))); dotSum+=d; if(d>dotMax) dotMax=d;
    }
    fprintf(stdout,"|dot| mean=%.4f max=%.4f\n",dotSum/nF,dotMax);
    fflush(stdout);

    // 4. Project to tangent plane + orthogonalize PD2 = n x PD1
    for(int i=0;i<nF;i++) {
        int f0=F(i,0), f1=F(i,1), f2=F(i,2);
        RowVector3d e1 = V.row(f1) - V.row(f0);
        RowVector3d e2 = V.row(f2) - V.row(f0);
        Vector3d n_vec = e1.cross(e2); double nl=n_vec.norm();
        if(nl>1e-12) n_vec/=nl; else n_vec=Vector3d(0,0,1);
        RowVector3d n_row = n_vec.transpose();
        RowVector3d u = PD1.row(i) - PD1.row(i).dot(n_row)*n_row;
        double ul=u.norm();
        if(ul>1e-12) PD1.row(i)=u/ul; else PD1.row(i)=RowVector3d(1,0,0);
        Vector3d pv(PD1(i,0),PD1(i,1),PD1(i,2));
        Vector3d v_vec = n_vec.cross(pv);
        double vl=v_vec.norm();
        if(vl>1e-12) PD2.row(i)=v_vec.transpose()/vl; else PD2.row(i)=RowVector3d(0,1,0);
    }
    fprintf(stdout,"Tangent projection done.\n"); fflush(stdout);

    // 4b. Detect sharp feature edges. Used by modes 3/4.
    Matrix<int,Dynamic,2> SE;
    std::set<std::pair<int,int> > featureEdgeSet;
    Matrix<int,Dynamic,3> featureSeams = Matrix<int,Dynamic,3>::Zero(nF,3);
    std::vector<std::vector<int> > hardFeatures;
    if(mode == 3 || mode == 4 || mode == 5) {
        if(useExternalEdges) {
            // Build the real mesh-edge set first (no re-detection allowed).
            std::set<std::pair<int,int> > meshEdgeSet;
            for(int f = 0; f < nF; f++)
                for(int k = 0; k < 3; k++) {
                    int a = F(f,k), b = F(f,(k+1)%3);
                    if(a > b) std::swap(a,b);
                    meshEdgeSet.insert(std::make_pair(a,b));
                }

            FILE *fp = fopen(structuralEdges, "r");
            if(!fp) { fprintf(stderr, "ERROR: cannot open structural edges %s\n", structuralEdges); return 1; }
            char line[4096];
            int rawCount=0, invalidCount=0, duplicateCount=0, unresolvedCount=0;
            int lineNo=0;
            while(fgets(line, sizeof(line), fp)) {
                lineNo++;
                if(line[0]=='\0' || line[0]=='#') continue;
                int u=-1, v=-1;
                int nread = sscanf(line, "%d %d", &u, &v);
                if(nread != 2) {
                    fprintf(stderr, "ERROR: structural edges line %d: expected 2 columns\n", lineNo);
                    fclose(fp); return 1;
                }
                rawCount++;
                if(u < 0 || v < 0 || u >= nV || v >= nV || u == v) {
                    invalidCount++;
                    fprintf(stderr, "ERROR: invalid structural edge (%d, %d) at line %d\n", u, v, lineNo);
                    fclose(fp); return 1;
                }
                if(u > v) std::swap(u, v);
                std::pair<int,int> key(u,v);
                if(featureEdgeSet.count(key)) {
                    duplicateCount++;
                    fprintf(stdout, "WARNING: duplicate structural edge (%d, %d) at line %d\n", u, v, lineNo);
                    continue;
                }
                if(!meshEdgeSet.count(key)) {
                    unresolvedCount++;
                    fprintf(stderr, "ERROR: structural edge (%d, %d) is not a real mesh edge\n", u, v);
                    fclose(fp); return 1;
                }
                featureEdgeSet.insert(key);
            }
            fclose(fp);

            for(int f = 0; f < nF; f++)
                for(int k = 0; k < 3; k++) {
                    int a = F(f,k), b = F(f,(k+1)%3);
                    if(a > b) std::swap(a,b);
                    if(featureEdgeSet.count(std::make_pair(a,b))) {
                        featureSeams(f,k) = 1;
                        hardFeatures.push_back({f,k});
                    }
                }

            fprintf(stdout, "Structural graph index base: 0\n");
            fprintf(stdout, "Loaded external structural edges: %d\n", (int)featureEdgeSet.size());
            fprintf(stdout, "Geometry edges: N/A (edge-file input)\n");
            fprintf(stdout, "Field-derived edges: N/A (edge-file input)\n");
            fprintf(stdout, "Invalid edges: %d\n", invalidCount);
            fprintf(stdout, "Duplicate edges: %d\n", duplicateCount);
            fprintf(stdout, "Unresolved mesh edges: %d\n", unresolvedCount);
            fprintf(stdout, "Resolved face-local hard constraints: %d\n", (int)hardFeatures.size());
            fflush(stdout);

            char path[512];
            snprintf(path, sizeof(path), "%s_resolved_structural_edges.txt", argv[4]);
            FILE *out = fopen(path, "w");
            if(!out) { fprintf(stderr, "ERROR: cannot write %s\n", path); return 1; }
            for(auto it = featureEdgeSet.begin(); it != featureEdgeSet.end(); ++it)
                fprintf(out, "%d %d\n", it->first, it->second);
            fclose(out);

            snprintf(path, sizeof(path), "%s_resolved_hard_features.tsv", argv[4]);
            out = fopen(path, "w");
            if(!out) { fprintf(stderr, "ERROR: cannot write %s\n", path); return 1; }
            fprintf(out, "face_id\tlocal_edge_id\tu\tv\tsource\tarc_id\tconstraint\tconfidence\n");
            for(size_t h=0; h<hardFeatures.size(); h++) {
                int f = hardFeatures[h][0], k = hardFeatures[h][1];
                int u = F(f,k), v = F(f,(k+1)%3);
                if(u > v) std::swap(u,v);
                fprintf(out, "%d\t%d\t%d\t%d\tNA\t-1\tNA\tNA\n", f, k, u, v);
            }
            fclose(out);
        } else {
            igl::sharp_edges(V, F, featureAngleDeg * igl::PI / 180.0, SE);
            for(int i = 0; i < SE.rows(); i++) {
                int a = SE(i,0), b = SE(i,1);
                if(a > b) std::swap(a,b);
                featureEdgeSet.insert(std::make_pair(a,b));
            }
            for(int f = 0; f < nF; f++) {
                for(int k = 0; k < 3; k++) {
                    int a = F(f,k), b = F(f,(k+1)%3);
                    if(a > b) std::swap(a,b);
                    if(featureEdgeSet.count(std::make_pair(a,b))) {
                        featureSeams(f,k) = 1;
                        hardFeatures.push_back({f,k});
                    }
                }
            }
            fprintf(stdout, "4c. Feature edges: %d (angle>%.1f deg), hard constraints: %zu\n",
                    (int)SE.rows(), featureAngleDeg, hardFeatures.size());
            fflush(stdout);
        }
    }

    // 5. Full MIQ pipeline
    MatrixXd BIS1,BIS2,BIS1c,BIS2c,X1c,X2c;
    Matrix<int,Dynamic,3> MMatch,Seams;
    Matrix<int,Dynamic,1> isSing,singIdx;

    if(mode != 0) {
    igl::compute_frame_field_bisectors(V,F,PD1,PD2,BIS1,BIS2);
    fprintf(stdout,"1. Bisectors done.\n"); fflush(stdout);
    igl::comb_cross_field(V,F,BIS1,BIS2,BIS1c,BIS2c);
    fprintf(stdout,"2. Comb cross field done.\n"); fflush(stdout);
    igl::cross_field_mismatch(V,F,BIS1c,BIS2c,true,MMatch);
    {int nz=0; for(int i=0;i<MMatch.rows();i++) for(int j=0;j<3;j++) if(MMatch(i,j)!=0) nz++;
     fprintf(stdout,"3. Mismatch: %d non-zero entries\n",nz); fflush(stdout);}
    igl::find_cross_field_singularities(V,F,MMatch,isSing,singIdx);
    {int n=0; for(int i=0;i<isSing.size();i++) if(isSing(i)!=0) n++;
     fprintf(stdout,"4. Singularities: %d\n",n); fflush(stdout);}
    igl::cut_mesh_from_singularities(V,F,MMatch,Seams);
    {int n=0; for(int i=0;i<Seams.rows();i++) for(int j=0;j<3;j++) if(Seams(i,j)!=0) n++;
     fprintf(stdout,"5. Seams: %d edges\n",n); fflush(stdout);}
    igl::comb_frame_field(V,F,PD1,PD2,BIS1c,BIS2c,X1c,X2c);
    fprintf(stdout,"6. Comb frame field done.\n"); fflush(stdout);

    // Recompute seams from X1c/X2c for consistency
    igl::compute_frame_field_bisectors(V,F,X1c,X2c,BIS1,BIS2);
    fprintf(stdout,"6a. Bisectors done.\n"); fflush(stdout);
    igl::comb_cross_field(V,F,BIS1,BIS2,BIS1c,BIS2c);
    fprintf(stdout,"6b. Comb done.\n"); fflush(stdout);
    igl::cross_field_mismatch(V,F,BIS1c,BIS2c,true,MMatch);
    {int nz=0; for(int i=0;i<MMatch.rows();i++) for(int j=0;j<3;j++) if(MMatch(i,j)!=0) nz++;
     fprintf(stdout,"6c. Mismatch: %d non-zero\n",nz); fflush(stdout);}
    igl::find_cross_field_singularities(V,F,MMatch,isSing,singIdx);
    {int n=0; for(int i=0;i<isSing.size();i++) if(isSing(i)!=0) n++;
     fprintf(stdout,"6d. Singularities: %d\n",n); fflush(stdout);}
    igl::cut_mesh_from_singularities(V,F,MMatch,Seams);
    {int n=0; for(int i=0;i<Seams.rows();i++) for(int j=0;j<3;j++) if(Seams(i,j)!=0) n++;
     fprintf(stdout,"6e. Seams: %d edges\n",n); fflush(stdout);}

    if(mode == 4 || mode == 5) {
        for(int i = 0; i < Seams.rows(); i++)
            for(int j = 0; j < 3; j++)
                if(featureSeams(i,j) != 0)
                    Seams(i,j) = 1;
        int n=0; for(int i=0;i<Seams.rows();i++) for(int j=0;j<3;j++) if(Seams(i,j)!=0) n++;
        fprintf(stdout,"6f. Seams with features: %d edges\n",n); fflush(stdout);
    }

    }
    // 7. MIQ with mode dispatch
    MatrixXd UV; MatrixXi FUV;
    if(mode == 0) {
        igl::copyleft::comiso::miq(V,F,PD1,PD2,UV,FUV,gSize,5.0,false,5);
        fprintf(stdout,"7. MIQ simple: UV=%d FUV=%d\n",(int)UV.rows(),(int)FUV.rows());
    } else if(mode == 1) {
        igl::copyleft::comiso::miq(V,F,X1c,X2c,MMatch,isSing,Seams,UV,FUV,gSize,5.0,false,5);
        fprintf(stdout,"7. MIQ full_pass1: UV=%d FUV=%d\n",(int)UV.rows(),(int)FUV.rows());
    } else {
        bool featureAware = (mode == 3 || mode == 4);
        if(featureAware) {
            igl::copyleft::comiso::miq(V,F,X1c,X2c,MMatch,isSing,Seams,UV,FUV,
                                       gSize,5.0,directRound,miqIter,5,true,true,
                                       std::vector<int>(), hardFeatures);
            fprintf(stdout,"7. MIQ feature-aware: UV=%d FUV=%d features=%zu iter=%d directRound=%d\n",
                    (int)UV.rows(),(int)FUV.rows(),hardFeatures.size(),miqIter,directRound?1:0);
        } else {
            igl::copyleft::comiso::miq(V,F,X1c,X2c,MMatch,isSing,Seams,UV,FUV,gSize,5.0,false,5);
        }
        fprintf(stdout,"7. MIQ full_pass2: UV=%d FUV=%d\n",(int)UV.rows(),(int)FUV.rows());
    }
    fflush(stdout);

    // 7. Save outputs
    char path[512];
    snprintf(path,sizeof(path),"%s_uv.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); fprintf(fp,"%d 2\n",(int)UV.rows());
     for(int i=0;i<UV.rows();i++) fprintf(fp,"%.15f %.15f\n",UV(i,0),UV(i,1)); fclose(fp);}

    snprintf(path,sizeof(path),"%s_fuv.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); fprintf(fp,"%d 3\n",(int)FUV.rows());
     for(int i=0;i<FUV.rows();i++) fprintf(fp,"%d %d %d\n",FUV(i,0),FUV(i,1),FUV(i,2)); fclose(fp);}

    snprintf(path,sizeof(path),"%s_combed_PD1.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); for(int i=0;i<X1c.rows();i++) fprintf(fp,"%d %.15f %.15f %.15f\n",i,X1c(i,0),X1c(i,1),X1c(i,2)); fclose(fp);}

    snprintf(path,sizeof(path),"%s_combed_PD2.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); for(int i=0;i<X2c.rows();i++) fprintf(fp,"%d %.15f %.15f %.15f\n",i,X2c(i,0),X2c(i,1),X2c(i,2)); fclose(fp);}

    snprintf(path,sizeof(path),"%s_mismatch.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); for(int i=0;i<MMatch.rows();i++) fprintf(fp,"%d %d %d\n",MMatch(i,0),MMatch(i,1),MMatch(i,2)); fclose(fp);}

    snprintf(path,sizeof(path),"%s_singularities.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); for(int i=0;i<isSing.size();i++) fprintf(fp,"%d %d\n",i,isSing(i)); fclose(fp);}

    snprintf(path,sizeof(path),"%s_singularities_detailed.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); for(int i=0;i<isSing.size();i++) fprintf(fp,"%d %d %d\n",i,isSing(i),singIdx(i)); fclose(fp);}

    snprintf(path,sizeof(path),"%s_seams.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); for(int i=0;i<Seams.rows();i++) fprintf(fp,"%d %d %d\n",Seams(i,0),Seams(i,1),Seams(i,2)); fclose(fp);}

    snprintf(path,sizeof(path),"%s_feature_edges.txt",argv[4]);
    {FILE*fp=fopen(path,"w"); for(int i=0;i<SE.rows();i++) fprintf(fp,"%d %d\n",SE(i,0),SE(i,1)); fclose(fp);}

    fprintf(stdout,"=== run_miq_from_field_full done ===\n");
    return 0;
}
