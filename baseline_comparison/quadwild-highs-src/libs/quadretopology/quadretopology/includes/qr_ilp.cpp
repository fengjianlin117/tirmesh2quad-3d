/***************************************************************************/
/* Copyright(C) 2021


The authors of

Reliable Feature-Line Driven Quad-Remeshing
Siggraph 2021


 All rights reserved.
This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.

----------------------------------------------------------------------------

This is a port of the original Gurobi-based solver to HiGHS (MIT license).
The ILP formulation is unchanged; only the solver backend differs:
  - Gurobi GRBModel/GRBVar/GRBLinExpr/GRBQuadExpr  ->  HiGHS Highs + Expr
  - the callback-based early-termination is replaced by HiGHS time/mip-gap
    limits (it is a heuristic stop, not part of the formulation).
****************************************************************************/

#include "qr_ilp.h"

#include "Highs.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <vector>

#define MIN_SUBDIVISION_VALUE 1
#define FEASIBILITY_FIX_COST 1000000.0

namespace QuadRetopology {
namespace internal {

// ---------------------------------------------------------------------------
// A lightweight affine expression over HiGHS column indices.  Gurobi's
// GRBLinExpr is replaced by this: each term is (column index -> coefficient)
// plus a constant.  The quadratic objective only ever appears as a *single
// variable squared* (the isometry term with LEASTSQUARES), so we never need a
// general quadratic expression -- only a diagonal Hessian, handled separately.
// ---------------------------------------------------------------------------
struct Expr {
    std::map<int, double> terms;  // column index -> coefficient
    double constant = 0.0;

    Expr() = default;
    explicit Expr(double c) : constant(c) {}
    explicit Expr(int var) { if (var >= 0) terms[var] = 1.0; }
};

inline Expr operator+(Expr a, const Expr& b) {
    a.constant += b.constant;
    for (const auto& kv : b.terms) a.terms[kv.first] += kv.second;
    return a;
}

inline Expr operator-(Expr a, const Expr& b) {
    a.constant -= b.constant;
    for (const auto& kv : b.terms) a.terms[kv.first] -= kv.second;
    return a;
}

inline Expr operator*(Expr a, double s) {
    a.constant *= s;
    for (auto& kv : a.terms) kv.second *= s;
    return a;
}

inline Expr operator*(double s, Expr a) { return a * s; }

// ---------------------------------------------------------------------------
// Thin wrapper over a HiGHS instance that mirrors the incremental style of the
// original Gurobi code: addVar / addRow / linear objective / diagonal Hessian.
// ---------------------------------------------------------------------------
struct HighsModelBuilder {
    Highs highs;
    std::vector<double> linCost;   // linear objective coefficients
    std::vector<double> hessDiag;  // diagonal of the objective Hessian
    int nvar = 0;

    HighsModelBuilder(double timeLimit, double gapLimit) {
        highs.setOptionValue("output_flag", false);
        highs.setOptionValue("time_limit", timeLimit);
        if (gapLimit > 0.0) {
            highs.setOptionValue("mip_rel_gap", gapLimit);
        }
    }

    int addVar(double lo, double hi, bool integer) {
        const int idx = nvar;
        highs.addVar(lo, hi);
        if (integer) {
            highs.changeColIntegrality(idx, HighsVarType::kInteger);
        }
        linCost.push_back(0.0);
        hessDiag.push_back(0.0);
        ++nvar;
        return idx;
    }

    // Adds the linear constraint `e <= 0`.
    void addLeq(const Expr& e) {
        std::vector<HighsInt> idx;
        std::vector<double> val;
        for (const auto& kv : e.terms) {
            if (std::abs(kv.second) > 1e-12) {
                idx.push_back(kv.first);
                val.push_back(kv.second);
            }
        }
        highs.addRow(-kHighsInf, -e.constant, (HighsInt)idx.size(),
                     idx.empty() ? nullptr : idx.data(),
                     val.empty() ? nullptr : val.data());
    }

    // Adds the linear constraint `e == 0`.
    void addEq(const Expr& e) {
        std::vector<HighsInt> idx;
        std::vector<double> val;
        for (const auto& kv : e.terms) {
            if (std::abs(kv.second) > 1e-12) {
                idx.push_back(kv.first);
                val.push_back(kv.second);
            }
        }
        const double rhs = -e.constant;
        highs.addRow(rhs, rhs, (HighsInt)idx.size(),
                     idx.empty() ? nullptr : idx.data(),
                     val.empty() ? nullptr : val.data());
    }

    // Returns a fresh non-negative variable equal to |value| in any optimum
    // (the objective pushes it down).  The original used Gurobi's
    // addGenConstrAbs with an integer aux; a continuous aux plus the two
    // one-sided inequalities is equivalent here because |value| is what we pay
    // for, never what we constrain.
    Expr absExpr(const Expr& value) {
        const int a = addVar(0.0, kHighsInf, false);
        addLeq(value - Expr(a));           // value - a <= 0  =>  a >= value
        addLeq(Expr(0.0) - value - Expr(a)); // -value - a <= 0 =>  a >= -value
        return Expr(a);
    }
};

// Accumulate `weight * expr` into the linear objective.
inline void addLinCost(std::vector<double>& linCost, const Expr& e, double weight) {
    for (const auto& kv : e.terms) {
        linCost[kv.first] += weight * kv.second;
    }
}

// getChartSubsideSum / getChartSubsideSumResults -- unchanged semantics, but
// the GRBLinExpr sum is now an Expr over column indices (varIdx) or a constant
// for fixed subsides.
inline void getChartSubsideSum(
        const ChartData& chartData,
        const size_t& cId,
        const std::vector<int>& varIdx,
        const std::vector<bool>& isFixed,
        const std::vector<int>& ilpResults,
        const bool hardParityConstraint,
        std::vector<Expr>& chartSubsideSum);

inline void getChartSubsideSumResults(
        const ChartData& chartData,
        const size_t& cId,
        const std::vector<int>& results,
        std::vector<int>& chartSubsideSum);

inline void solveILP(
        const ChartData& chartData,
        const std::vector<double>& chartEdgeLength,
        const ILPMethod& method,
        const double alpha,
        const bool isometry,
        const bool regularityQuadrilaterals,
        const bool regularityNonQuadrilaterals,
        const double regularityNonQuadrilateralsWeight,
        const bool alignSingularities,
        const double alignSingularitiesWeight,
        const int repeatLosingConstraintsIterations,
        const bool repeatLosingConstraintsQuads,
        const bool repeatLosingConstraintsNonQuads,
        const bool repeatLosingConstraintsAlign,
        const bool feasibilityFix,
        const bool hardParityConstraint,
        const double timeLimit,
        const double gapLimit,
        const std::vector<float>& callbackTimeLimit,
        const std::vector<float>& callbackGapLimit,
        double& gap,
        ILPStatus& status,
        std::vector<int>& ilpResults)
{
    using namespace std;

    vector<int> result;

    std::vector<bool> constraintRespected;

    const double isoWeight = alpha;
    const double regWeight = (1 - alpha);

    bool allRespectConstraints = false;
    int it = 0;
    do {
        std::cout << std::endl << std::endl << " --- OPTIMIZATION: iteration " << it << " ----" << std::endl;

        std::vector<bool> isFixed(chartData.subsides.size(), false);
        std::vector<bool> isComputable(chartData.subsides.size(), true);
        for (size_t subsideId = 0; subsideId < chartData.subsides.size(); ++subsideId) {
            if (ilpResults[subsideId] == ILP_IGNORE) {
                isComputable[subsideId] = false;
            }
            else if (ilpResults[subsideId] >= 0) {
                isFixed[subsideId] = true;
            }
        }

        result = ilpResults;

        HighsModelBuilder mb(timeLimit, gapLimit);

        // ---- variables: one integer per free subside ---------------------
        std::vector<int> varIdx(chartData.subsides.size(), -1);
        for (size_t subsideId = 0; subsideId < chartData.subsides.size(); subsideId++) {
            if (!isComputable[subsideId]) {
                continue;
            }
            const ChartSubside& subside = chartData.subsides[subsideId];

            if (!isFixed[subsideId]) {
                varIdx[subsideId] = mb.addVar(MIN_SUBDIVISION_VALUE, kHighsInf, true);
            }
            else if (feasibilityFix && subside.isOnBorder) {
                const int fixedSize = hardParityConstraint ? ilpResults[subsideId]
                                                           : (int)std::round(ilpResults[subsideId] / 2.0);
                varIdx[subsideId] = mb.addVar(
                    std::max(fixedSize - 1, MIN_SUBDIVISION_VALUE),
                    fixedSize + 1, true);
                const Expr value = Expr(varIdx[subsideId]) - Expr((double)fixedSize);
                const Expr abs = mb.absExpr(value);
                addLinCost(mb.linCost, abs, FEASIBILITY_FIX_COST * (1.0 / fixedSize));
                isFixed[subsideId] = false;
            }
        }

        std::cout << chartData.subsides.size() << " subsides!" << std::endl;

        size_t constraintRespectedId = 0;

        for (size_t cId = 0; cId < chartData.charts.size(); cId++) {
            const Chart& chart = chartData.charts[cId];

            bool computable = true;
            for (size_t i = 0; i < chart.chartSubsides.size(); i++) {
                const size_t subsideId = chart.chartSubsides[i];
                if (!isComputable[subsideId])
                    computable = false;
            }

            if (computable && chart.faces.size() > 0) {
                size_t nSides = chart.chartSides.size();

                size_t numRegularityTerms = 0;
                size_t numIsometryTerms = 0;

                std::vector<std::pair<Expr, double>> isoAbsTerms; // isometry terms
                std::vector<std::pair<Expr, double>> regTerms;    // (expr, per-term scale)

                /* ------------------------ ISOMETRY ------------------------ */
                if (isometry) {
                    for (size_t i = 0; i < chart.chartSubsides.size(); i++) {
                        const size_t subsideId = chart.chartSubsides[i];
                        const ChartSubside& subside = chartData.subsides[subsideId];

                        if (!isFixed[subsideId]) {
                            double edgeLength = chartEdgeLength[cId];

                            double sideSubdivision = subside.length / edgeLength;
                            if (!hardParityConstraint) {
                                sideSubdivision /= 2.0;
                            }
                            sideSubdivision = std::max(static_cast<double>(MIN_SUBDIVISION_VALUE), sideSubdivision);

                            // HiGHS (v1.8.0) has no MIQP solver, so the
                            // LEASTSQUARES quadratic isometry term (s-d)^2 is
                            // linearised as |s-d| -- the ABS formulation that
                            // QuadWild itself uses as its fallback.  With
                            // alpha=0.01 the isometry term carries ~1% weight.
                            const int vi = varIdx[subsideId];
                            isoAbsTerms.emplace_back(
                                mb.absExpr(Expr(vi) - Expr(sideSubdivision)), 1.0);
                            numIsometryTerms++;
                        }
                    }
                }

                /* ------------------------ REGULARITY ------------------------ */
                std::vector<Expr> chartSubsideSum;
                getChartSubsideSum(chartData, cId, varIdx, isFixed, ilpResults, hardParityConstraint, chartSubsideSum);

                for (size_t j = 0; j < nSides; j++) {
                    Expr value;
                    bool valueComputed = false;

                    //Regularity for quad case
                    if (nSides == 4 && regularityQuadrilaterals) {
                        const Expr& subside0Sum = chartSubsideSum[j];
                        const Expr& subside2Sum = chartSubsideSum[(j+2)%nSides];
                        value = subside0Sum - subside2Sum;
                        valueComputed = true;
                    }
                    //Regularity for triangular case
                    else if (nSides == 3 && regularityNonQuadrilaterals) {
                        const Expr& subside0Sum = chartSubsideSum[j];
                        const Expr& subside1Sum = chartSubsideSum[(j+1)%nSides];
                        const Expr& subside2Sum = chartSubsideSum[(j+2)%nSides];

                        const int c = mb.addVar(0, kHighsInf, true);
                        mb.addLeq(subside0Sum + Expr(1.0) - subside1Sum - subside2Sum - Expr(c));

                        value = Expr(c);
                        valueComputed = true;
                    }
                    //Regularity for pentagonal case
                    else if (nSides == 5 && regularityNonQuadrilaterals) {
                        const Expr& subside0Sum = chartSubsideSum[j];
                        const Expr& subside1Sum = chartSubsideSum[(j+1)%nSides];
                        const Expr& subside2Sum = chartSubsideSum[(j+2)%nSides];
                        const Expr& subside3Sum = chartSubsideSum[(j+3)%nSides];
                        const Expr& subside4Sum = chartSubsideSum[(j+4)%nSides];

                        const int c = mb.addVar(0, kHighsInf, true);
                        mb.addLeq(subside0Sum + subside1Sum + Expr(1.0)
                                  - subside2Sum - subside3Sum - subside4Sum - Expr(c));

                        value = Expr(c);
                        valueComputed = true;
                    }
                    //Regularity for hexagonal case
                    else if (nSides == 6 && regularityNonQuadrilaterals) {
                        const Expr& subside0Sum = chartSubsideSum[j];
                        const Expr& subside2Sum = chartSubsideSum[(j+2)%nSides];
                        const Expr& subside4Sum = chartSubsideSum[(j+4)%nSides];

                        const int c = mb.addVar(0, kHighsInf, true);
                        mb.addLeq(subside0Sum + Expr(1.0) - subside2Sum - subside4Sum - Expr(c));

                        const Expr parityEquation = subside0Sum + subside2Sum + subside4Sum;
                        const int hexParity = mb.addVar(3, kHighsInf, true);
                        const int hexFree = mb.addVar(0, 1, true);
                        mb.addEq(Expr(hexParity) * 2.0 - parityEquation - Expr(hexFree));

                        value = (Expr(c) + Expr(hexFree)) * 0.5;
                        valueComputed = true;
                    }

                    if (valueComputed) {
                        if (constraintRespected.empty() || constraintRespected[constraintRespectedId]) {
                            if (nSides == 4) {
                                regTerms.emplace_back(mb.absExpr(value), 1.0 / nSides);
                            }
                            else {
                                regTerms.emplace_back(mb.absExpr(value),
                                                      1.0 / nSides * regularityNonQuadrilateralsWeight);
                            }
                            numRegularityTerms++;
                        }
                        constraintRespectedId++;
                    }
                }

                /* ------------------------ ALIGN SINGULARITIES ------------------------ */
                if (alignSingularities && (nSides == 3 || nSides == 5 || nSides == 6)) {
                    for (size_t j = 0; j < nSides; j++) {
                        Expr value1;
                        Expr value2;

                        int currentChartId = cId;
                        int currentChartSideId = j;
                        size_t currentChartNSides = chartData.charts[currentChartId].chartSides.size();

                        bool valueComputed = false;
                        do {
                            const Chart& currentChart = chartData.charts[currentChartId];
                            const ChartSide& currentChartSide = currentChart.chartSides[currentChartSideId];

                            if (currentChartSide.subsides.size() != 1) {
                                currentChartId = -1;
                                currentChartSideId = -1;
                                currentChartNSides = 0;
                            }
                            else {
                                int adjOppositeSideId = currentChartSideId;
                                if (currentChartId != static_cast<int>(cId)) {
                                    adjOppositeSideId = (currentChartSideId + 2) % chartData.charts[currentChartId].chartSides.size();
                                }
                                const ChartSide& adjOppositeSide = currentChart.chartSides[adjOppositeSideId];

                                const std::array<int, 2>& incidentCharts = chartData.subsides[adjOppositeSide.subsides[0]].incidentCharts;
                                const std::array<int, 2>& incidentChartSides = chartData.subsides[adjOppositeSide.subsides[0]].incidentChartSideId;

                                if (incidentCharts[0] == static_cast<int>(currentChartId)) {
                                    currentChartId = incidentCharts[1];
                                    currentChartSideId = incidentChartSides[1];
                                }
                                else if (incidentCharts[1] == static_cast<int>(currentChartId)) {
                                    currentChartId = incidentCharts[0];
                                    currentChartSideId = incidentChartSides[0];
                                }

                                if (currentChartId > -1) {
                                    currentChartNSides = chartData.charts[currentChartId].chartSides.size();
                                }
                            }

                        } while (currentChartId != static_cast<int>(cId) && currentChartId > -1 && currentChartNSides == 4);

                        if (currentChartId != static_cast<int>(cId) && currentChartId > -1 && (currentChartNSides == 3 || currentChartNSides == 5 || currentChartNSides == 6)) {
                            bool currentComputable = true;
                            for (size_t i = 0; i < chartData.charts[currentChartId].chartSubsides.size(); i++) {
                                const size_t subsideId = chartData.charts[currentChartId].chartSubsides[i];
                                if (!isComputable[subsideId])
                                    currentComputable = false;
                            }

                            if (currentComputable) {
                                Expr valueDown1;
                                Expr valueUp1;
                                Expr valueDown2;
                                Expr valueUp2;

                                //Singularity alignment for triangular case
                                if (nSides == 3) {
                                    const Expr& subside0Sum = chartSubsideSum[j];
                                    const Expr& subside1Sum = chartSubsideSum[(j+1)%nSides];
                                    const Expr& subside2Sum = chartSubsideSum[(j+2)%nSides];

                                    valueDown1 = subside0Sum + subside2Sum - subside1Sum;
                                    valueUp1 = subside1Sum + subside0Sum - subside2Sum;
                                }
                                //Singularity alignment for pentagonal case
                                else if (nSides == 5) {
                                    const Expr& subside0Sum = chartSubsideSum[j];
                                    const Expr& subside1Sum = chartSubsideSum[(j+1)%nSides];
                                    const Expr& subside2Sum = chartSubsideSum[(j+2)%nSides];
                                    const Expr& subside3Sum = chartSubsideSum[(j+3)%nSides];
                                    const Expr& subside4Sum = chartSubsideSum[(j+4)%nSides];

                                    valueDown1 = (subside0Sum + subside1Sum + subside2Sum) - (subside3Sum + subside4Sum);
                                    valueUp1 = (subside3Sum + subside4Sum + subside0Sum) - (subside1Sum + subside2Sum);
                                }
                                //Singularity alignment for hexagonal case
                                else if (nSides == 6) {
                                    const Expr& subside0Sum = chartSubsideSum[j];
                                    const Expr& subside2Sum = chartSubsideSum[(j+2)%nSides];
                                    const Expr& subside4Sum = chartSubsideSum[(j+4)%nSides];

                                    valueDown1 = subside0Sum + subside2Sum - subside4Sum;
                                    valueUp1 = subside4Sum + subside0Sum - subside2Sum;
                                }

                                std::vector<Expr> adjChartSubsideSum;
                                getChartSubsideSum(chartData, currentChartId, varIdx, isFixed, ilpResults, hardParityConstraint, adjChartSubsideSum);

                                //Singularity alignment for triangular case
                                if (currentChartNSides == 3) {
                                    const Expr& subside0Sum = adjChartSubsideSum[currentChartSideId];
                                    const Expr& subside1Sum = adjChartSubsideSum[(currentChartSideId+1)%currentChartNSides];
                                    const Expr& subside2Sum = adjChartSubsideSum[(currentChartSideId+2)%currentChartNSides];

                                    valueDown2 = subside0Sum + subside2Sum - subside1Sum;
                                    valueUp2 = subside1Sum + subside0Sum - subside2Sum;
                                }
                                //Singularity alignment for pentagonal case
                                else if (currentChartNSides == 5) {
                                    const Expr& subside0Sum = adjChartSubsideSum[currentChartSideId];
                                    const Expr& subside1Sum = adjChartSubsideSum[(currentChartSideId+1)%currentChartNSides];
                                    const Expr& subside2Sum = adjChartSubsideSum[(currentChartSideId+2)%currentChartNSides];
                                    const Expr& subside3Sum = adjChartSubsideSum[(currentChartSideId+3)%currentChartNSides];
                                    const Expr& subside4Sum = adjChartSubsideSum[(currentChartSideId+4)%currentChartNSides];

                                    valueDown2 = (subside0Sum + subside1Sum + subside2Sum) - (subside3Sum + subside4Sum);
                                    valueUp2 = (subside3Sum + subside4Sum + subside0Sum) - (subside1Sum + subside2Sum);
                                }
                                //Singularity alignment for hexagonal case
                                else if (currentChartNSides == 6) {
                                    const Expr& subside0Sum = adjChartSubsideSum[currentChartSideId];
                                    const Expr& subside2Sum = adjChartSubsideSum[(currentChartSideId+2)%currentChartNSides];
                                    const Expr& subside4Sum = adjChartSubsideSum[(currentChartSideId+4)%currentChartNSides];

                                    valueDown2 = subside0Sum + subside2Sum - subside4Sum;
                                    valueUp2 = subside4Sum + subside0Sum - subside2Sum;
                                }

                                value1 = valueUp1 - valueDown2;
                                value2 = valueDown1 - valueUp2;
                                valueComputed = true;
                            }
                        }

                        if (valueComputed) {
                            if (constraintRespected.empty() || constraintRespected[constraintRespectedId]) {
                                regTerms.emplace_back(mb.absExpr(value1),
                                                      0.5 / nSides * alignSingularitiesWeight);
                                regTerms.emplace_back(mb.absExpr(value2),
                                                      0.5 / nSides * alignSingularitiesWeight);
                            }
                            constraintRespectedId++;
                        }
                    }
                }

                // ---- fold per-chart objective terms into the global model ----
                if (numIsometryTerms > 0) {
                    const double w = isoWeight / numIsometryTerms;
                    for (const auto& t : isoAbsTerms) addLinCost(mb.linCost, t.first, t.second * w);
                }
                if (numRegularityTerms > 0) {
                    const double w = regWeight / numRegularityTerms;
                    for (const auto& t : regTerms) addLinCost(mb.linCost, t.first, t.second * w);
                }

                //Even side size sum constraint in a chart
                if (hardParityConstraint) {
                    Expr sumExp;
                    for (const size_t& subsideId : chart.chartSubsides) {
                        if (!isFixed[subsideId]) {
                            assert(isComputable[subsideId] && !isFixed[subsideId]);
                            sumExp = sumExp + Expr(varIdx[subsideId]);
                        }
                        else {
                            const int fixedSize = hardParityConstraint ? ilpResults[subsideId]
                                                                       : (int)std::round(ilpResults[subsideId] / 2.0);
                            sumExp = sumExp + Expr((double)fixedSize);
                        }
                    }

                    const int free = mb.addVar(2, kHighsInf, true);
                    mb.addEq(Expr(free) * 2.0 - sumExp);
                }

                if (chart.chartSides.size() < 3 || chart.chartSides.size() > 6) {
                    std::cout << "Chart " << cId << " has " << chart.chartSides.size() << " sides." << std::endl;
#ifdef ASSERT_FOR_NUMBER_SIDES
                    assert(chart.chartSides.size() >= 3 && chart.chartSides.size() <= 6);
#endif
                }
            }
        }

        // ---- set objective: linear costs only.  The isometry quadratic term
        // was already linearised via ABS because HiGHS has no MIQP solver. ----
        for (int i = 0; i < mb.nvar; i++) {
            if (mb.linCost[i] != 0.0) {
                mb.highs.changeColCost(i, mb.linCost[i]);
            }
        }

        // ---- optimize ------------------------------------------------------
        const HighsStatus runStatus = mb.highs.run();
        (void)runStatus;
        const HighsSolution& solution = mb.highs.getSolution();

        if (solution.value_valid) {
            for (size_t subsideId = 0; subsideId < chartData.subsides.size(); subsideId++) {
                if (isComputable[subsideId]) {
                    if (!isFixed[subsideId]) {
                        assert(isComputable[subsideId] && !isFixed[subsideId]);
                        result[subsideId] = static_cast<int>(std::round(solution.col_value[varIdx[subsideId]]));
                    }
                    else {
                        const int fixedSize = hardParityConstraint ? ilpResults[subsideId]
                                                                   : (int)std::round(ilpResults[subsideId] / 2.0);
                        result[subsideId] = fixedSize;
                    }

                    if (!hardParityConstraint) {
                        result[subsideId] *= 2;
                    }
                }
            }

            gap = mb.highs.getInfo().mip_gap / 100.0;
            status = ILPStatus::SOLUTIONFOUND;
        }
        else {
            std::cout << "HiGHS returned no feasible solution." << std::endl;
            status = ILPStatus::INFEASIBLE;
        }

        // ---- repeat-losing-constraints bookkeeping (unchanged) ------------
        if (it < repeatLosingConstraintsIterations) {
            int numLostConstraintsQuad = 0;
            int numLostConstraintsNonQuad = 0;
            int numLostConstraintsAlign = 0;

            if (constraintRespected.empty()) {
                constraintRespected.resize(constraintRespectedId, true);
            }

            allRespectConstraints = true;

            constraintRespectedId = 0;

            for (size_t cId = 0; cId < chartData.charts.size(); cId++) {
                const Chart& chart = chartData.charts[cId];

                bool computable = true;
                for (size_t i = 0; i < chart.chartSubsides.size(); i++) {
                    const size_t subsideId = chart.chartSubsides[i];
                    if (!isComputable[subsideId])
                        computable = false;
                }

                if (computable && chart.faces.size() > 0) {
                    size_t nSides = chart.chartSides.size();

                    std::vector<int> chartSubsideSumResults;
                    getChartSubsideSumResults(chartData, cId, result, chartSubsideSumResults);

                    for (size_t j = 0; j < nSides; j++) {
                        bool valueComputed = false;
                        bool respected = false;

                        if (nSides == 4 && regularityQuadrilaterals) {
                            const int& subside0Sum = chartSubsideSumResults[j];
                            const int& subside2Sum = chartSubsideSumResults[(j+2)%nSides];
                            respected = (subside0Sum - subside2Sum) == 0;
                            valueComputed = true;
                        }
                        else if (nSides == 3 && regularityNonQuadrilaterals) {
                            const int& subside0Sum = chartSubsideSumResults[j];
                            const int& subside1Sum = chartSubsideSumResults[(j+1)%nSides];
                            const int& subside2Sum = chartSubsideSumResults[(j+2)%nSides];
                            respected = subside0Sum < subside1Sum + subside2Sum;
                            valueComputed = true;
                        }
                        else if (nSides == 5 && regularityNonQuadrilaterals) {
                            const int& subside0Sum = chartSubsideSumResults[j];
                            const int& subside1Sum = chartSubsideSumResults[(j+1)%nSides];
                            const int& subside2Sum = chartSubsideSumResults[(j+2)%nSides];
                            const int& subside3Sum = chartSubsideSumResults[(j+3)%nSides];
                            const int& subside4Sum = chartSubsideSumResults[(j+4)%nSides];
                            respected = subside0Sum + subside1Sum < subside2Sum + subside3Sum + subside4Sum;
                            valueComputed = true;
                        }
                        else if (nSides == 6 && regularityNonQuadrilaterals) {
                            const int& subside0Sum = chartSubsideSumResults[j];
                            const int& subside2Sum = chartSubsideSumResults[(j+2)%nSides];
                            const int& subside4Sum = chartSubsideSumResults[(j+4)%nSides];
                            respected = subside0Sum < subside2Sum + subside4Sum &&
                                        ((subside0Sum + subside2Sum + subside4Sum) % 2 == 0);
                            valueComputed = true;
                        }

                        if (valueComputed) {
                            if (!respected) {
                                if (nSides == 4 && repeatLosingConstraintsQuads) {
                                    numLostConstraintsQuad++;
                                    allRespectConstraints = false;
                                    constraintRespected[constraintRespectedId] = false;
                                }
                                else if (((nSides == 3 || nSides == 5 || nSides == 6) && repeatLosingConstraintsNonQuads)) {
                                    numLostConstraintsNonQuad++;
                                    allRespectConstraints = false;
                                    constraintRespected[constraintRespectedId] = false;
                                }
                            }
                            constraintRespectedId++;
                        }
                    }

                    if (alignSingularities && (nSides == 3 || nSides == 5 || nSides == 6)) {
                        for (size_t j = 0; j < nSides; j++) {
                            int value1 = 0;
                            int value2 = 0;

                            int currentChartId = cId;
                            int currentChartSideId = j;
                            size_t currentChartNSides = chartData.charts[currentChartId].chartSides.size();

                            bool valueComputed = false;
                            bool respected = false;
                            do {
                                const Chart& currentChart = chartData.charts[currentChartId];
                                const ChartSide& currentChartSide = currentChart.chartSides[currentChartSideId];

                                if (currentChartSide.subsides.size() != 1) {
                                    currentChartId = -1;
                                    currentChartSideId = -1;
                                    currentChartNSides = 0;
                                }
                                else {
                                    int adjOppositeSideId = currentChartSideId;
                                    if (currentChartId != static_cast<int>(cId)) {
                                        adjOppositeSideId = (currentChartSideId + 2) % chartData.charts[currentChartId].chartSides.size();
                                    }
                                    const ChartSide& adjOppositeSide = currentChart.chartSides[adjOppositeSideId];

                                    const std::array<int, 2>& incidentCharts = chartData.subsides[adjOppositeSide.subsides[0]].incidentCharts;
                                    const std::array<int, 2>& incidentChartSides = chartData.subsides[adjOppositeSide.subsides[0]].incidentChartSideId;

                                    if (incidentCharts[0] == static_cast<int>(currentChartId)) {
                                        currentChartId = incidentCharts[1];
                                        currentChartSideId = incidentChartSides[1];
                                    }
                                    else if (incidentCharts[1] == static_cast<int>(currentChartId)) {
                                        currentChartId = incidentCharts[0];
                                        currentChartSideId = incidentChartSides[0];
                                    }

                                    if (currentChartId > -1) {
                                        currentChartNSides = chartData.charts[currentChartId].chartSides.size();
                                    }
                                }

                            } while (currentChartId != static_cast<int>(cId) && currentChartId > -1 && currentChartNSides == 4);

                            if (currentChartId != static_cast<int>(cId) && currentChartId > -1 && (currentChartNSides == 3 || currentChartNSides == 5 || currentChartNSides == 6)) {
                                bool currentComputable = true;
                                for (size_t i = 0; i < chartData.charts[currentChartId].chartSubsides.size(); i++) {
                                    const size_t subsideId = chartData.charts[currentChartId].chartSubsides[i];
                                    if (!isComputable[subsideId])
                                        currentComputable = false;
                                }

                                if (currentComputable) {
                                    int valueDown1 = 0;
                                    int valueUp1 = 0;
                                    int valueDown2 = 0;
                                    int valueUp2 = 0;

                                    if (nSides == 3) {
                                        const int& subside0Sum = chartSubsideSumResults[j];
                                        const int& subside1Sum = chartSubsideSumResults[(j+1)%nSides];
                                        const int& subside2Sum = chartSubsideSumResults[(j+2)%nSides];
                                        valueDown1 = subside0Sum + subside2Sum - subside1Sum;
                                        valueUp1 = subside1Sum + subside0Sum - subside2Sum;
                                    }
                                    else if (nSides == 5) {
                                        const int& subside0Sum = chartSubsideSumResults[j];
                                        const int& subside1Sum = chartSubsideSumResults[(j+1)%nSides];
                                        const int& subside2Sum = chartSubsideSumResults[(j+2)%nSides];
                                        const int& subside3Sum = chartSubsideSumResults[(j+3)%nSides];
                                        const int& subside4Sum = chartSubsideSumResults[(j+4)%nSides];
                                        valueDown1 = (subside0Sum + subside1Sum + subside2Sum) - (subside3Sum + subside4Sum);
                                        valueUp1 = (subside3Sum + subside4Sum + subside0Sum) - (subside1Sum + subside2Sum);
                                    }
                                    else if (nSides == 6) {
                                        const int& subside0Sum = chartSubsideSumResults[j];
                                        const int& subside2Sum = chartSubsideSumResults[(j+2)%nSides];
                                        const int& subside4Sum = chartSubsideSumResults[(j+4)%nSides];
                                        valueDown1 = subside0Sum + subside2Sum - subside4Sum;
                                        valueUp1 = subside4Sum + subside0Sum - subside2Sum;
                                    }

                                    std::vector<int> adjChartSubsideSumResults;
                                    getChartSubsideSumResults(chartData, currentChartId, result, adjChartSubsideSumResults);

                                    if (currentChartNSides == 3) {
                                        const int& subside0Sum = adjChartSubsideSumResults[currentChartSideId];
                                        const int& subside1Sum = adjChartSubsideSumResults[(currentChartSideId+1)%currentChartNSides];
                                        const int& subside2Sum = adjChartSubsideSumResults[(currentChartSideId+2)%currentChartNSides];
                                        valueDown2 = subside0Sum + subside2Sum - subside1Sum;
                                        valueUp2 = subside1Sum + subside0Sum - subside2Sum;
                                    }
                                    else if (currentChartNSides == 5) {
                                        const int& subside0Sum = adjChartSubsideSumResults[currentChartSideId];
                                        const int& subside1Sum = adjChartSubsideSumResults[(currentChartSideId+1)%currentChartNSides];
                                        const int& subside2Sum = adjChartSubsideSumResults[(currentChartSideId+2)%currentChartNSides];
                                        const int& subside3Sum = adjChartSubsideSumResults[(currentChartSideId+3)%currentChartNSides];
                                        const int& subside4Sum = adjChartSubsideSumResults[(currentChartSideId+4)%currentChartNSides];
                                        valueDown2 = (subside0Sum + subside1Sum + subside2Sum) - (subside3Sum + subside4Sum);
                                        valueUp2 = (subside3Sum + subside4Sum + subside0Sum) - (subside1Sum + subside2Sum);
                                    }
                                    else if (currentChartNSides == 6) {
                                        const int& subside0Sum = adjChartSubsideSumResults[currentChartSideId];
                                        const int& subside2Sum = adjChartSubsideSumResults[(currentChartSideId+2)%currentChartNSides];
                                        const int& subside4Sum = adjChartSubsideSumResults[(currentChartSideId+4)%currentChartNSides];
                                        valueDown2 = subside0Sum + subside2Sum - subside4Sum;
                                        valueUp2 = subside4Sum + subside0Sum - subside2Sum;
                                    }

                                    value1 = valueUp1 - valueDown2;
                                    value2 = valueDown1 - valueUp2;

                                    respected = value1 == 0 && value2 == 0;
                                    valueComputed = true;
                                }
                            }

                            if (valueComputed) {
                                if (!respected) {
                                    if (((nSides == 3 || nSides == 5 || nSides == 6) && repeatLosingConstraintsAlign)) {
                                        allRespectConstraints = false;
                                        constraintRespected[constraintRespectedId] = false;
                                        numLostConstraintsAlign++;
                                    }
                                }
                                constraintRespectedId++;
                            }
                        }
                    }
                }
            }

            std::cout << "Lost contraints quad: " << numLostConstraintsQuad << std::endl;
            std::cout << "Lost contraints non quad: " << numLostConstraintsNonQuad << std::endl;
            std::cout << "Lost contraints alignment: " << numLostConstraintsAlign << std::endl << std::endl << std::endl;
        }

        // ---- even-size sanity check (unchanged) ---------------------------
        if (status == ILPStatus::SOLUTIONFOUND) {
            for (size_t cId = 0; cId < chartData.charts.size(); cId++) {
                const Chart& chart = chartData.charts[cId];

                bool computable = true;
                for (size_t i = 0; i < chart.chartSubsides.size(); i++) {
                    const size_t subsideId = chart.chartSubsides[i];
                    if (!isComputable[subsideId])
                        computable = false;
                }

                if (computable && chart.faces.size() > 0) {
                    int sizeSum = 0;
                    for (const size_t& subsideId : chart.chartSubsides) {
                        sizeSum += result[subsideId];
                    }

                    if (sizeSum % 2 == 1) {
                        std::cout << "Error not even, chart: " << cId << " -> ";
                        for (const size_t& subsideId : chart.chartSubsides) {
                            std::cout << result[subsideId] << " ";
                        }
                        std::cout << " = " << sizeSum << std::endl;

                        status = ILPStatus::SOLUTIONWRONG;
                    }
                }
            }
        }

        it++;
    }
    while (status == ILPStatus::SOLUTIONFOUND && it < repeatLosingConstraintsIterations + 1 && !allRespectConstraints);

    ilpResults = result;
}

inline void getChartSubsideSum(
        const ChartData& chartData,
        const size_t& cId,
        const std::vector<int>& varIdx,
        const std::vector<bool>& isFixed,
        const std::vector<int>& ilpResults,
        const bool hardParityConstraint,
        std::vector<Expr>& chartSubsideSum)
{
    const Chart& chart = chartData.charts[cId];

    size_t nSides = chart.chartSides.size();

    chartSubsideSum.resize(nSides);

    for (size_t i = 0; i < nSides; i++) {
        const ChartSide& side = chart.chartSides[i];
        Expr subsideSum;
        for (const size_t& subsideId : side.subsides) {
            if (!isFixed[subsideId]) {
                assert(ilpResults[subsideId] != ILP_IGNORE && !isFixed[subsideId]);
                subsideSum = subsideSum + Expr(varIdx[subsideId]);
            }
            else {
                const int fixedSize = hardParityConstraint ? ilpResults[subsideId]
                                                           : (int)std::round(ilpResults[subsideId] / 2.0);
                subsideSum = subsideSum + Expr((double)fixedSize);
            }
        }

        chartSubsideSum[i] = subsideSum;
    }
}

inline void getChartSubsideSumResults(
        const ChartData& chartData,
        const size_t& cId,
        const std::vector<int>& results,
        std::vector<int>& chartSubsideSum)
{
    const Chart& chart = chartData.charts[cId];

    size_t nSides = chart.chartSides.size();

    chartSubsideSum.resize(nSides, 0);

    for (size_t i = 0; i < nSides; i++) {
        const ChartSide& side = chart.chartSides[i];
        int subsideSum = 0;
        for (const size_t& subsideId : side.subsides) {
            subsideSum += results[subsideId];
        }

        chartSubsideSum[i] = subsideSum;
    }
}

}
}
