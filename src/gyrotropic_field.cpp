/* Copyright (C) 2005-2026 Massachusetts Institute of Technology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
 */

/* Filling a gyrotropic_field_susceptibility: sigma and the per-point bias /
   damping rows, evaluated at the Yee points of every owned chunk through a
   vectorized gyrotropic_coefficient_function.

   This is the per-point counterpart of structure_chunk::add_susceptibility,
   which samples sigma point by point through material_function::sigma_row.
   Susceptibilities are point-sampled there too (no subpixel averaging), so a
   smooth coefficient function gives the same sampling the geometry path
   gives a staircase, without the staircase.  A medium with a real edge should
   integrate over the voxel inside its own callback if it wants to. */

#include <algorithm>
#include <cmath>
#include <vector>

#include "meep_internals.hpp"

using namespace std;

namespace meep {

namespace {

/* Yee points per callback.  Bounds the transient memory (xyz, sigma and rows
   in double: 9 * 8 bytes a point) independently of the chunk size, while
   keeping a Python callback's per-call overhead negligible. */
const size_t gyro_field_batch_points = size_t(1) << 20;

bool point_outside(const double x[3], const double lo[3], const double hi[3], ndim dim) {
  for (int d = X; d <= Z; ++d)
    if (has_direction(dim, direction(d)) && (x[d] < lo[d] || x[d] > hi[d])) return true;
  return false;
}

} // namespace

void structure_chunk::add_gyrotropic_field_susceptibility(
    gyrotropic_coefficient_function &f, field_type ft, const gyrotropic_field_susceptibility &sus) {
  if (ft != E_stuff && ft != H_stuff) meep::abort("susceptibilities must be for E or H fields");
  if (gv.dim == Dcyl) meep::abort("gyrotropic media require Cartesian coordinates\n");

  gyrotropic_field_susceptibility *newsus =
      static_cast<gyrotropic_field_susceptibility *>(sus.clone());
  newsus->next = NULL;
  newsus->ntot = gv.ntot();
  newsus->clear_rows(); // the prototype carries no rows, but be sure

  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  const bool bounded = f.bounds(lo, hi);
  bool misses = false;
  if (bounded) {
    const volume around = gv.surroundings();
    for (int d = X; d <= Z; ++d)
      if (has_direction(gv.dim, direction(d)) &&
          (around.in_direction_max(direction(d)) < lo[d] ||
           around.in_direction_min(direction(d)) > hi[d]))
        misses = true;
  }

  if (is_mine() && !misses) FOR_FT_COMPONENTS(ft, c) if (gv.has_field(c)) {
        const direction dc = component_direction(c);
        if (dc != X && dc != Y && dc != Z) continue;
        const size_t ntot = gv.ntot();

        realnum *s = NULL;
        realnum *rows_out[GYRO_FIELD_NUM_ROWS] = {NULL};
        std::vector<ptrdiff_t> idx;
        std::vector<double> xyz, sig, rows;
        idx.reserve(std::min(ntot, gyro_field_batch_points));
        xyz.reserve(3 * std::min(ntot, gyro_field_batch_points));

        // Evaluate the queued points and scatter the nonzero ones.
        auto flush = [&]() {
          const size_t n = idx.size();
          if (!n) return;
          sig.assign(n, 0.0);
          rows.assign(size_t(GYRO_FIELD_NUM_ROWS) * n, 0.0);
          f.eval(c, n, xyz.data(), sig.data(), rows.data());
          for (size_t j = 0; j < n; ++j) {
            const double sj = sig[j];
            if (!std::isfinite(sj))
              meep::abort("gyrotropic_field_susceptibility: non-finite sigma at (%g, %g, %g)\n",
                          xyz[3 * j], xyz[3 * j + 1], xyz[3 * j + 2]);
            // the off-diagonal link weights are sqrt(sigma_i sigma_n) (update_P)
            if (sj < 0)
              meep::abort("gyrotropic_field_susceptibility: negative sigma %g at (%g, %g, %g)\n",
                          sj, xyz[3 * j], xyz[3 * j + 1], xyz[3 * j + 2]);
            if (sj == 0) continue;
            if (!s) {
              s = new realnum[ntot]();
              for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k)
                rows_out[k] = new realnum[ntot]();
            }
            s[idx[j]] = realnum(sj);
            for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) {
              const double v = rows[size_t(k) * n + j];
              if (!std::isfinite(v))
                meep::abort("gyrotropic_field_susceptibility: non-finite coefficient row %d at "
                            "(%g, %g, %g)\n",
                            k, xyz[3 * j], xyz[3 * j + 1], xyz[3 * j + 2]);
              rows_out[k][idx[j]] = realnum(v);
            }
          }
          idx.clear();
          xyz.clear();
        };

        LOOP_OVER_VOL(gv, c, i) {
          IVEC_LOOP_LOC(gv, here);
          double x[3] = {0, 0, 0};
          for (int d = X; d <= Z; ++d)
            if (has_direction(gv.dim, direction(d))) x[d] = here.in_direction(direction(d));
          if (bounded && point_outside(x, lo, hi, gv.dim)) continue;
          idx.push_back(i);
          xyz.insert(xyz.end(), x, x + 3);
          if (idx.size() >= gyro_field_batch_points) flush();
        }
        flush();

        if (s) {
          newsus->sigma[c][dc] = s;
          newsus->trivial_sigma[c][dc] = false;
          for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k)
            newsus->coef[c][k] = rows_out[k];
        }
      }

  // as in add_susceptibility: prepend to the chiP list
  newsus->next = chiP[ft];
  chiP[ft] = newsus;
}

void structure::add_gyrotropic_field_susceptibility(gyrotropic_coefficient_function &f,
                                                    field_type ft,
                                                    const gyrotropic_field_susceptibility &sus) {
  material_ir.reset();
  changing_chunks();
  for (int i = 0; i < num_chunks; i++)
    chunks[i]->add_gyrotropic_field_susceptibility(f, ft, sus);

  /* Synchronize trivial_sigma across chunks and processes, exactly as
     structure::add_susceptibility does: a component is nontrivial everywhere
     if it is nontrivial anywhere (boundary communication relies on it). */
  int trivial_sigma[NUM_FIELD_COMPONENTS][5];
  FOR_COMPONENTS(c) FOR_DIRECTIONS(d) { trivial_sigma[c][d] = true; }
  for (int i = 0; i < num_chunks; i++) {
    const susceptibility *newsus = chunks[i]->chiP[ft];
    FOR_FT_COMPONENTS(ft, c) FOR_DIRECTIONS(d) {
      trivial_sigma[c][d] = trivial_sigma[c][d] && newsus->trivial_sigma[c][d];
    }
  }
  int trivial_sigma_sync[NUM_FIELD_COMPONENTS][5];
  and_to_all(&trivial_sigma[0][0], &trivial_sigma_sync[0][0], NUM_FIELD_COMPONENTS * 5);
  for (int i = 0; i < num_chunks; i++) {
    susceptibility *newsus = chunks[i]->chiP[ft];
    FOR_FT_COMPONENTS(ft, c) FOR_DIRECTIONS(d) {
      newsus->trivial_sigma[c][d] = trivial_sigma_sync[c][d];
    }
  }

  if (verbosity > 0) {
    size_t points = 0;
    for (int i = 0; i < num_chunks; i++) {
      if (!chunks[i]->is_mine()) continue;
      const susceptibility *newsus = chunks[i]->chiP[ft];
      FOR_FT_COMPONENTS(ft, c) {
        const realnum *s = newsus->sigma[c][component_direction(c)];
        if (!s) continue;
        LOOP_OVER_VOL_OWNED(chunks[i]->gv, c, n) { points += s[n] != 0; }
      }
    }
    points = sum_to_all(points);
    master_printf("gyrotropic field %s susceptibility: frequency=%g, %zu Yee points\n",
                  sus.get_model() == GYROTROPIC_DRUDE ? "drude" : "lorentzian",
                  double(sus.get_omega_0()), points);
  }
}

} // namespace meep
