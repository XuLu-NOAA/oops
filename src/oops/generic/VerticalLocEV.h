/*
 * (C) Copyright 2020-2021 UCAR
 * 
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0. 
 */

#ifndef OOPS_GENERIC_VERTICALLOCEV_H_
#define OOPS_GENERIC_VERTICALLOCEV_H_

#include <Eigen/Dense>

#include <memory>
#include <string>
#include <vector>

#include <boost/make_unique.hpp>

#include "eckit/config/Configuration.h"
#include "eckit/exception/Exceptions.h"

#include "oops/base/Geometry.h"
#include "oops/base/Increment4D.h"
#include "oops/base/IncrementSet.h"
#include "oops/base/LocalIncrement.h"
#include "oops/generic/gc99.h"
#include "oops/interface/GeometryIterator.h"
#include "oops/util/Logger.h"
#include "oops/util/ObjectCounter.h"

namespace oops {
  class Variables;

/*!
 * See Lei 2018 JAMES for more details
 *
 * Lei, L., Whitaker, J. S., & Bishop, C. ( 2018). Improving assimilation
 * of radiance observations by implementing model space localization in an
 * ensemble Kalman filter. Journal of Advances in Modeling Earth Systems, 10,
 * 3221– 3232. https://doi.org/10.1029/2018MS001468
 */

// ----------------------------------------------------------------------------
template<typename MODEL>
class VerticalLocEV: private util::ObjectCounter<VerticalLocEV<MODEL>> {
  typedef Geometry<MODEL>            Geometry_;
  typedef GeometryIterator<MODEL>    GeometryIterator_;
  typedef Increment4D<MODEL>         Increment4D_;
  typedef IncrementSet<MODEL>        IncrementSet_;
  typedef State<MODEL>               State_;

 public:
  static const std::string classname() {return "oops::VerticalLocEV";}

  VerticalLocEV(const eckit::Configuration &, const State_ &, const Variables &);

// modulate an increment
  void modulateIncrement(const Increment4D_ &, IncrementSet_ &) const;

// modulate an increment with a single eigenmode \p ieig (overwrites incrOut).
// Allows callers to process one modulated member at a time instead of
// holding all neig modulated increments in memory at once.
  void modulateIncrement(const Increment4D_ &, const size_t ieig, Increment4D_ &) const;

// modulate an incrementEnsemble at a {gridPoint, timeSlice}
  Eigen::MatrixXd modulateIncrement(const IncrementSet_ &,
                                    const GeometryIterator_ &, size_t) const;

// returns number of retained eigen modes
  size_t neig() const {return neig_;}

// tests if the truncation and rescaling are done properly
  bool testTruncateEvecs(const Geometry_ &);

 private:
// compute vertical correlations and eigen vectors
  Eigen::MatrixXd computeCorrMatrix(const Geometry_ &);
  void computeCorrMatrixEvec(const Eigen::MatrixXd &);

// truncate Evec sequence
  size_t truncateEvecs();

// replicate eigen vectors for increment vars
  std::vector<double> replicateEigenVector(size_t, const LocalIncrement &) const;

// populate 3D increment array of eigen vectors
  void populateIncrementEnsembleWithEVs();
// IO for eigen vectors
  void writeEVsToDisk(const eckit::Configuration &) const;
  void readEVsFromDisk(const Geometry_ &, const util::DateTime &,
                       const eckit::Configuration &);

 private:
  Eigen::MatrixXd Evecs_;
  Eigen::VectorXd Evals_;
  size_t neig_;
  std::unique_ptr<IncrementSet_> sqrtVertLoc_;
  // if true store EVs as explicit 3D fields
  // TODO(frolovsa) depriciate 1D storage in the future
  // once we see no issues with always using 3D
  bool EVsStoredAs3D_ = true;  // if true store EVs as explicit 3D fields
  // increment variables for which vertical localization will be computed
  const Variables incvars_;
  double vertLocToll_;
  double vertLocDist_;
  std::string locUnits_;
  bool readEVs_;
  std::string levelFor2D_;
};
// -----------------------------------------------------------------------------
template<typename MODEL>
  VerticalLocEV<MODEL>::VerticalLocEV(const eckit::Configuration & conf,
                                      const State_ & x, const Variables & incvars)
  : sqrtVertLoc_(), incvars_(incvars),
    vertLocToll_(conf.getDouble("fraction of retained variance", 1.0)),
    vertLocDist_(conf.getDouble("lengthscale")), locUnits_(conf.getString("lengthscale units")),
    readEVs_(conf.getBool("read eigen vectors", false)),
    levelFor2D_(conf.getString("level for 2d variables",
                              x.geometry().levelsAreTopDown() ? "last" : "first"))
{
    // Single-level variables are assumed to be surface variables by default.
    const std::string expectedLevel = x.geometry().levelsAreTopDown() ? "last" : "first";
    if (levelFor2D_ != "first" && levelFor2D_ != "last") {
      ABORT("VerticalLocEV: set 'level for 2d variables' to 'first' or 'last'");
    }
    if (levelFor2D_ != expectedLevel) {
      oops::Log::warning() << "VerticalLocEV: configured level for 2d variables ("
                          << levelFor2D_ << ") differs from the detected surface level ("
                          << expectedLevel << ")" << std::endl;
    }
    oops::Log::info() << "VerticalLocEV: level for 2d variables: "
                     << levelFor2D_ << std::endl;

    // read vertical localization configuration

    if (readEVs_) {
      oops::Log::info() << "Reading precomputed vertical localization EVs from disk" << std::endl;
      readEVsFromDisk(x.geometry(), x.validTime(), conf);
      neig_ = sqrtVertLoc_->ens_size();
    } else {
      oops::Log::info() << "Computing vertical localization EVs from scratch" << std::endl;
      // compute vertical corrleation matrix fo nLevs
      Eigen::MatrixXd cov = computeCorrMatrix(x.geometry());
      // compute truncated correlation matrix
      computeCorrMatrixEvec(cov);
      neig_ = truncateEvecs();
      // convert EVs to 3D if needed
      if (EVsStoredAs3D_) {
        std::vector<util::DateTime> times{x.validTime()};
        std::vector<int> members(neig_);
        std::iota(members.begin(), members.end(), 0);
        sqrtVertLoc_ = std::make_unique<IncrementSet_>
                        (x.geometry(), incvars_, times, oops::mpi::myself(), members);
        populateIncrementEnsembleWithEVs();
      }
    }

    if (conf.getBool("write eigen vectors", false)) { writeEVsToDisk(conf); }
  }

// -----------------------------------------------------------------------------
template<typename MODEL>
  void VerticalLocEV<MODEL>::populateIncrementEnsembleWithEVs() {
    const Geometry_ & geom = (*sqrtVertLoc_)[0].geometry();
    for (size_t ieig=0; ieig < neig_; ++ieig) {
      std::vector<double> EvecRepl;
      std::vector<int> lastVarLens;
      (*sqrtVertLoc_)[ieig].ones();
      for (GeometryIterator_ gpi = geom.begin(); gpi != geom.end(); ++gpi) {
        oops::LocalIncrement gp = (*sqrtVertLoc_)[ieig].getLocal(gpi);
        // Reuse the replicated eigenvector for an unchanged local layout.
        if (EvecRepl.empty() || lastVarLens != gp.getVarLens()) {
          EvecRepl = replicateEigenVector(ieig, gp);
          lastVarLens = gp.getVarLens();
        }
        gp *= EvecRepl;
        (*sqrtVertLoc_)[ieig].setLocal(gp, gpi);
      }
    }
  }

// -----------------------------------------------------------------------------
template<typename MODEL>
  void VerticalLocEV<MODEL>::writeEVsToDisk(const eckit::Configuration & config) const {
    eckit::LocalConfiguration outConfig(config, "list of eigen vectors to write");
    sqrtVertLoc_->write(outConfig);
  }

// -----------------------------------------------------------------------------
template<typename MODEL>
  void VerticalLocEV<MODEL>::readEVsFromDisk(const Geometry_ & geom,
                                             const util::DateTime & tslot,
                                             const eckit::Configuration & config) {
    std::vector<eckit::LocalConfiguration> memberConfig;
    config.get("list of eigen vectors to read", memberConfig);
    std::vector<util::DateTime> times{tslot};
    std::vector<int> members(memberConfig.size());
    std::iota(members.begin(), members.end(), 0);
    sqrtVertLoc_ = std::make_unique<IncrementSet_>(
                     geom, incvars_, times, oops::mpi::myself(), members);
    // Loop over all ensemble members
    for (size_t jj = 0; jj < memberConfig.size(); ++jj) {
      (*sqrtVertLoc_)[jj].read(memberConfig[jj]);
    }
    // TODO(frolovsa) check that correlation matrix has 1 on the diagnoal.
    // If not, assume that fewer vectors were read and renormalize
  }

// -------------------------------------------------------------------------------------------------
template<typename MODEL>
  Eigen::MatrixXd VerticalLocEV<MODEL>::computeCorrMatrix(const Geometry_ & geom) {
    std::vector<double> vCoord = geom.verticalCoord(locUnits_);
    size_t nlevs = vCoord.size();

    // compute vertical correlations and eigen vectors
    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(nlevs, nlevs);
    for (size_t jj=0; jj < nlevs; ++jj) {
      for (size_t ii=jj; ii < nlevs; ++ii) {
        cov(ii, jj) = oops::gc99(std::abs(vCoord[jj]-vCoord[ii])/vertLocDist_);
      }
    }

    return cov;
  }


// -------------------------------------------------------------------------------------------------
template<typename MODEL>
  void VerticalLocEV<MODEL>::computeCorrMatrixEvec(const Eigen::MatrixXd & cov) {
    // compute eigen decomposition of vertical correlation matrix
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cov);
    Evals_ = es.eigenvalues().real();
    Evecs_ = es.eigenvectors().real();

    // reverse order, largest eigen value first.
    Evals_.reverseInPlace();
    Evecs_.rowwise().reverseInPlace();
  }

// -------------------------------------------------------------------------------------------------
template<typename MODEL>
  size_t VerticalLocEV<MODEL>::truncateEvecs() {
  // truncate Evec sequence to retain "toll" percetage of total variance
    double evalsum = Evals_.sum();

    // assert condition on the trace of the correlation matrix
    if ((evalsum-Evals_.size()) > 1e-5) {
      Log::error() << "VerticalLocEV trace(cov)~=cov.size: trace(cov)=" <<
                       evalsum << "cov.size=" << Evals_.size() << std::endl;
      throw eckit::BadValue("VerticalLocEV trace(cov)~=cov.size");
    }

    // compute number of evals bellow tolerence
    double frac = 0.0;
    size_t neig = 0;
    for (int ii=0; ii < Evals_.size(); ++ii) {
      frac += Evals_[ii];
      neig += 1;
      if (frac/evalsum >= vertLocToll_) { break; }
    }
    frac = frac/evalsum;

    oops::Log::info() << "Retaining frac: " << frac << std::endl;
    oops::Log::info() << "Retaining neig vectors in vert. loc.: " << neig << std::endl;

    // compute Eivec(:,i)=Eivec(:,i)*sqrt(Evals(i)/frac)
    // i.e. make Evecs_=sgrt(cov)
    Evals_.array() *= 1/frac;
    for (int ii=0; ii < Evals_.size(); ++ii) {
      Evecs_.array().col(ii) *= std::sqrt(Evals_(ii));
    }

    // truncate to keep neig
    Evecs_.conservativeResize(Eigen::NoChange, neig);
    Evals_.conservativeResize(neig);

    // assert that the trace of the new and old cov is the same
    if ((evalsum-Evals_.sum()) > 1e-5) {
      Log::error() << "VerticalLocEV::truncateEvecs trace(cov)~=trace(covTrunc): " <<
          " trace(cov)=" << evalsum << " trace(covTrunc)=" << Evals_.sum() <<
          " diff=" << (evalsum-Evals_.sum()) << std::endl;
      throw eckit::BadValue("VerticalLocEV::truncateEvecs trace(cov)~=trace(covTrunc)");
    }

    // return number of truncated eigen values
    return neig;
  }


// -----------------------------------------------------------------------------
template<typename MODEL>
bool VerticalLocEV<MODEL>::testTruncateEvecs(const Geometry_ & geom) {
  // only do this test if we are computing EVs from scratch
  // if reading from disk return true
  if (readEVs_) {return true;}

  // make reference solution
  Eigen::MatrixXd cov = computeCorrMatrix(geom);
  // only the lower traingle of cov is stored
  // transform to full matrix
  Eigen::MatrixXd covOld = cov+cov.transpose();
  covOld.diagonal() = covOld.diagonal()/2;

  // recreate covNew from stored Evecs
  Eigen::MatrixXd covNew = Evecs_*Evecs_.transpose();

  covNew = covNew.array() - covOld.array();

  bool rv = (covNew.diagonal().sum() - cov.diagonal().sum()) < 1e-5;
  return rv;
}

// -----------------------------------------------------------------------------
template<typename MODEL>
void VerticalLocEV<MODEL>::modulateIncrement(const Increment4D_ & incr,
                                      IncrementSet_ & incrsOut) const {
  // modulate an increment incr using Eivec_
  // returns incrsOut

  // Replicate the eigenvector according to the local increment layout.

  for (size_t ieig=0; ieig < neig_; ++ieig) {
    // modulate an increment
    for (size_t itime=0; itime < incr.size(); ++itime) {
      if (EVsStoredAs3D_) {  // if EVs stored as 3D use oops operation for schur_product
        incrsOut(itime, ieig) = (*sqrtVertLoc_)[ieig];
        incrsOut(itime, ieig).schur_product_with(incr[itime]);
      } else {
        std::vector<double> EvecRepl;
        std::vector<int> lastVarLens;
        const Geometry_ & geom = incr[itime].geometry();
        for (GeometryIterator_ gpi = geom.begin(); gpi != geom.end(); ++gpi) {
          oops::LocalIncrement gp = incr[itime].getLocal(gpi);
          if (EvecRepl.empty() || lastVarLens != gp.getVarLens()) {
            EvecRepl = replicateEigenVector(ieig, gp);
            lastVarLens = gp.getVarLens();
          }
          gp *= EvecRepl;
          incrsOut(itime, ieig).setLocal(gp, gpi);
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
template<typename MODEL>
void VerticalLocEV<MODEL>::modulateIncrement(const Increment4D_ & incr,
                                             const size_t ieig,
                                             Increment4D_ & incrOut) const {
  // modulate an increment incr with eigenmode ieig only; same arithmetic as
  // the all-eigenmode overload above, but the caller can process modulated
  // members one at a time instead of storing all neig of them.
  for (size_t itime=0; itime < incr.size(); ++itime) {
    if (EVsStoredAs3D_) {  // if EVs stored as 3D use oops operation for schur_product
      incrOut[itime] = (*sqrtVertLoc_)[ieig];
      incrOut[itime].schur_product_with(incr[itime]);
    } else {
      std::vector<double> EvecRepl;
      std::vector<int> lastVarLens;
      const Geometry_ & geom = incr[itime].geometry();
      for (GeometryIterator_ gpi = geom.begin(); gpi != geom.end(); ++gpi) {
        oops::LocalIncrement gp = incr[itime].getLocal(gpi);
        if (EvecRepl.empty() || lastVarLens != gp.getVarLens()) {
          EvecRepl = replicateEigenVector(ieig, gp);
          lastVarLens = gp.getVarLens();
        }
        gp *= EvecRepl;
        incrOut[itime].setLocal(gp, gpi);
      }
    }
  }
}

// -----------------------------------------------------------------------------
template<typename MODEL>
Eigen::MatrixXd VerticalLocEV<MODEL>::modulateIncrement(
                                  const IncrementSet_ & incrs,
                                  const GeometryIterator_ & gi,
                                  size_t itime) const {
    // modulate an increment at grid point

    const size_t nens = incrs.ens_size();
    ASSERT(nens > 0);
    const auto gp0 = incrs(itime, 0).getLocal(gi);
    const size_t nv = gp0.getVals().size();

    Eigen::MatrixXd Z(nv, neig_*nens);
    std::vector<std::vector<double>> eigenVectors(neig_);
    for (size_t ieig=0; ieig < neig_; ++ieig) {
        if (EVsStoredAs3D_) {
            const auto ev = (*sqrtVertLoc_)[ieig].getLocal(gi);
            eigenVectors[ieig] = ev.getVals();
        } else {
            eigenVectors[ieig] = replicateEigenVector(ieig, gp0);
        }
        ASSERT(eigenVectors[ieig].size() == nv);
    }

    size_t ii = 0;
    for (size_t iens=0; iens < nens; ++iens) {
        const auto gp = incrs(itime, iens).getLocal(gi);
        const auto & etmp2 = gp.getVals();
        ASSERT(etmp2.size() == nv);
        for (size_t ieig=0; ieig < neig_; ++ieig) {
            // modulate and assign
            for (size_t iv=0; iv < nv; ++iv) {
                Z(iv, ii) = eigenVectors[ieig][iv]*etmp2[iv];
            }
            ++ii;
        }
    }
    return Z;
}

// -----------------------------------------------------------------------------
template<typename MODEL>
std::vector<double> VerticalLocEV<MODEL>::replicateEigenVector(
    size_t ieig, const LocalIncrement & gp) const {
  // Match the actual packed variable dimensions and ordering.
  const auto & varlens = gp.getVarLens();
  const size_t nlevs = Evecs_.rows();
  ASSERT(nlevs > 0);
  ASSERT(ieig < static_cast<size_t>(Evecs_.cols()));
  ASSERT(varlens.size() == gp.getVars().size());

  std::vector<double> etmp;
  etmp.reserve(gp.getVals().size());
  for (const int nlev : varlens) {
    if (nlev > 0 && static_cast<size_t>(nlev) == nlevs) {
      for (size_t ilev=0; ilev < nlevs; ++ilev) {
        etmp.push_back(Evecs_(ilev, ieig));
      }
    } else if (nlev == 1) {
      // Single-level variables are associated with the configured end of the column.
      const size_t ilev = (levelFor2D_ == "first") ? 0 : nlevs - 1;
      etmp.push_back(Evecs_(ilev, ieig));
    } else {
      ABORT("VerticalLocEV: unsupported vertical dimension");
    }
  }
  ASSERT(etmp.size() == gp.getVals().size());
  return etmp;
}

}  // namespace oops

#endif  // OOPS_GENERIC_VERTICALLOCEV_H_
