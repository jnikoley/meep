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

/* This file implements dispersive materials for Meep via a
   polarization P = \chi(\omega) W, where W is e.g. E or H.  Each
   subclass of the susceptibility class should implement a different
   type of \chi(\omega).  The subclass knows how to timestep P given W
   at the current (and possibly previous) timestep, and any additional
   internal data that needs to be allocated along with P.

   Each \chi(\omega) is spatially multiplied by a (scalar) sigma
   array.  The meep::fields class is responsible for allocating P and
   sigma and passing them to susceptibility::update_P. */

#include <cmath>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "meep.hpp"
#include "meep_internals.hpp"

using namespace std;

namespace meep {

int susceptibility::cur_id = 0;

susceptibility *susceptibility::clone() const { return new susceptibility(*this); }

// generic base class definition.
std::complex<realnum> susceptibility::chi1(realnum freq, realnum sigma) {
  (void)freq;
  (void)sigma;
  return std::complex<realnum>(0, 0);
}

void susceptibility::delete_internal_data(void *data) const { free(data); }

/* Return whether or not we need to allocate P[c][cmp].  (We don't need to
   allocate P[c] if we can be sure it will be zero.)

   We are a bit wasteful because if sigma is nontrivial in *any* chunk,
   we allocate the corresponding P on *every* owned chunk.  This greatly
   simplifies communication in boundaries.cpp, because we can be sure that
   one chunk has a P then any chunk it borders has the same P, so we don't
   have to worry about communicating with something that doesn't exist.
   TODO: reduce memory usage (bookkeeping seem much harder, though).
*/
bool susceptibility::needs_P(component c, int cmp, realnum *W[NUM_FIELD_COMPONENTS][2]) const {
  if (!is_electric(c) && !is_magnetic(c)) return false;
  FOR_DIRECTIONS(d) {
    if (!trivial_sigma[c][d] && W[direction_component(c, d)][cmp]) return true;
  }
  return false;
}

/* return whether we need the notowned parts of the W field --
   by default, this is only the case if sigma has offdiagonal components
   coupling P to W.   (See needs_P: again, this true if the notowned
   W is needed in *any* chunk.) */
bool susceptibility::needs_W_notowned(component c, realnum *W[NUM_FIELD_COMPONENTS][2]) const {
  FOR_DIRECTIONS(d) {
    if (d != component_direction(c)) {
      component cP = direction_component(c, d);
      if (needs_P(cP, 0, W) && !trivial_sigma[cP][component_direction(c)]) return true;
    }
  }
  return false;
}

typedef struct {
  size_t sz_data;
  size_t ntot;
  int zeroed; // payload is still calloc's zero pages (see init_internal_data)
  realnum *P[NUM_FIELD_COMPONENTS][2];
  realnum *P_prev[NUM_FIELD_COMPONENTS][2];
  realnum data[1];
} lorentzian_data;

// for Lorentzian susc. the internal data is just a backup of P from
// the previous timestep.
void *lorentzian_susceptibility::new_internal_data(realnum *W[NUM_FIELD_COMPONENTS][2],
                                                   const grid_volume &gv) const {
  int num = 0;
  FOR_COMPONENTS(c) DOCMP2 {
    if (needs_P(c, cmp, W)) num += 2 * gv.ntot();
  }
  size_t sz = sizeof(lorentzian_data) + sizeof(realnum) * (num - 1);
  lorentzian_data *d = (lorentzian_data *)calloc(1, sz);
  if (d == NULL) meep::abort("%s:%i:out of memory(%lu)", __FILE__, __LINE__, sz);
  d->sz_data = sz;
  d->zeroed = 1;
  return (void *)d;
}

void lorentzian_susceptibility::init_internal_data(realnum *W[NUM_FIELD_COMPONENTS][2], realnum dt,
                                                   const grid_volume &gv, void *data) const {
  (void)dt; // unused
  lorentzian_data *d = (lorentzian_data *)data;
  size_t sz_data = d->sz_data;
  // A fresh block is already zero; clearing it again would commit every page.
  memset(d, 0, d->zeroed ? offsetof(lorentzian_data, data) : sz_data);
  d->sz_data = sz_data;
  size_t ntot = d->ntot = gv.ntot();
  realnum *P = d->data;
  realnum *P_prev = d->data + ntot;
  FOR_COMPONENTS(c) DOCMP2 {
    if (needs_P(c, cmp, W)) {
      d->P[c][cmp] = P;
      d->P_prev[c][cmp] = P_prev;
      P += 2 * ntot;
      P_prev += 2 * ntot;
    }
  }
}

void *lorentzian_susceptibility::copy_internal_data(void *data) const {
  lorentzian_data *d = (lorentzian_data *)data;
  if (!d) return 0;
  lorentzian_data *dnew = (lorentzian_data *)malloc(d->sz_data);
  memcpy(dnew, d, d->sz_data);
  dnew->zeroed = 0;
  size_t ntot = d->ntot;
  realnum *P = dnew->data;
  realnum *P_prev = dnew->data + ntot;
  FOR_COMPONENTS(c) DOCMP2 {
    if (d->P[c][cmp]) {
      dnew->P[c][cmp] = P;
      dnew->P_prev[c][cmp] = P_prev;
      P += 2 * ntot;
      P_prev += 2 * ntot;
    }
  }
  return (void *)dnew;
}

#if 0
/* Return true if the discretized Lorentzian ODE is intrinsically unstable,
   i.e. if it corresponds to a filter with a pole z outside the unit circle.
   Note that the pole satisfies the quadratic equation:
            (z + 1/z - 2)/dt^2 + g*(z - 1/z)/(2*dt) + w^2 = 0
   where w = 2*pi*omega_0 and g = 2*pi*gamma.   It is just a little
   algebra from this to get the condition for a root with |z| > 1.

   FIXME: this test seems to be too conservative (issue #12) */
static bool lorentzian_unstable(realnum omega_0, realnum gamma, realnum dt) {
  realnum w = 2 * pi * omega_0, g = 2 * pi * gamma;
  realnum g2 = g * dt / 2, w2 = (w * dt) * (w * dt);
  realnum b = (1 - w2 / 2) / (1 + g2), c = (1 - g2) / (1 + g2);
  return b * b > c && 2 * b * b - c + 2 * fabs(b) * sqrt(b * b - c) > 1;
}
#endif

#define SWAP(t, a, b)                                                                              \
  {                                                                                                \
    t SWAP_temp = a;                                                                               \
    a = b;                                                                                         \
    b = SWAP_temp;                                                                                 \
  }

// stable averaging of offdiagonal components
#define OFFDIAG(u, g, sx, s)                                                                       \
  (0.25 * ((g[i] + g[i - sx]) * u[i] + (g[i + s] + g[(i + s) - sx]) * u[i + s]))

void lorentzian_susceptibility::update_P(realnum *W[NUM_FIELD_COMPONENTS][2],
                                         realnum *W_prev[NUM_FIELD_COMPONENTS][2], realnum dt,
                                         const grid_volume &gv, void *P_internal_data) const {
  lorentzian_data *d = (lorentzian_data *)P_internal_data;
  const realnum omega2pi = 2 * pi * omega_0, g2pi = gamma * 2 * pi;
  const realnum omega0dtsqr = omega2pi * omega2pi * dt * dt;
  const realnum gamma1inv = 1 / (1 + g2pi * dt / 2), gamma1 = (1 - g2pi * dt / 2);
  const realnum omega0dtsqr_denom = no_omega_0_denominator ? 0 : omega0dtsqr;
  (void)W_prev; // unused;

  // TODO: add back lorentzian_unstable(omega_0, gamma, dt) if we can improve the stability test

  FOR_COMPONENTS(c) DOCMP2 {
    if (d->P[c][cmp]) {
      const realnum *w = W[c][cmp], *s = sigma[c][component_direction(c)];
      if (w && s) {
        realnum *p = d->P[c][cmp], *pp = d->P_prev[c][cmp];

        // directions/strides for offdiagonal terms, similar to update_eh
        const direction d = component_direction(c);
        const ptrdiff_t is = gv.stride(d) * (is_magnetic(c) ? -1 : +1);
        direction d1 = cycle_direction(gv.dim, d, 1);
        component c1 = direction_component(c, d1);
        ptrdiff_t is1 = gv.stride(d1) * (is_magnetic(c) ? -1 : +1);
        const realnum *w1 = W[c1][cmp];
        const realnum *s1 = w1 ? sigma[c][d1] : NULL;
        direction d2 = cycle_direction(gv.dim, d, 2);
        component c2 = direction_component(c, d2);
        ptrdiff_t is2 = gv.stride(d2) * (is_magnetic(c) ? -1 : +1);
        const realnum *w2 = W[c2][cmp];
        const realnum *s2 = w2 ? sigma[c][d2] : NULL;

        if (s2 && !s1) { // make s1 the non-NULL one if possible
          SWAP(direction, d1, d2);
          SWAP(component, c1, c2);
          SWAP(ptrdiff_t, is1, is2);
          SWAP(const realnum *, w1, w2);
          SWAP(const realnum *, s1, s2);
        }
        if (s1 && s2) { // 3x3 anisotropic
          PLOOP_OVER_VOL_OWNED(gv, c, i) {
            // s[i] != 0 check is a bit of a hack to work around
            // some instabilities that occur near the boundaries
            // of materials; see PR #666
            if (s[i] != 0) {
              realnum pcur = p[i];
              p[i] = gamma1inv * (pcur * (2 - omega0dtsqr_denom) - gamma1 * pp[i] +
                                  omega0dtsqr * (s[i] * w[i] + OFFDIAG(s1, w1, is1, is) +
                                                 OFFDIAG(s2, w2, is2, is)));
              pp[i] = pcur;
            }
          }
        }
        else if (s1) { // 2x2 anisotropic
          PLOOP_OVER_VOL_OWNED(gv, c, i) {
            if (s[i] != 0) { // see above
              realnum pcur = p[i];
              p[i] = gamma1inv * (pcur * (2 - omega0dtsqr_denom) - gamma1 * pp[i] +
                                  omega0dtsqr * (s[i] * w[i] + OFFDIAG(s1, w1, is1, is)));
              pp[i] = pcur;
            }
          }
        }
        else { // isotropic
          PLOOP_OVER_VOL_OWNED(gv, c, i) {
            realnum pcur = p[i];
            p[i] = gamma1inv *
                   (pcur * (2 - omega0dtsqr_denom) - gamma1 * pp[i] + omega0dtsqr * (s[i] * w[i]));
            pp[i] = pcur;
          }
        }
      }
    }
  }
}

void lorentzian_susceptibility::subtract_P(field_type ft,
                                           realnum *f_minus_p[NUM_FIELD_COMPONENTS][2],
                                           void *P_internal_data) const {
  lorentzian_data *d = (lorentzian_data *)P_internal_data;
  field_type ft2 = ft == E_stuff ? D_stuff : B_stuff; // for sources etc.
  size_t ntot = d->ntot;
  FOR_FT_COMPONENTS(ft, ec) DOCMP2 {
    if (d->P[ec][cmp]) {
      component dc = field_type_component(ft2, ec);
      if (f_minus_p[dc][cmp]) {
        realnum *p = d->P[ec][cmp];
        realnum *fmp = f_minus_p[dc][cmp];
        for (size_t i = 0; i < ntot; ++i)
          fmp[i] -= p[i];
      }
    }
  }
}

int lorentzian_susceptibility::num_cinternal_notowned_needed(component c,
                                                             void *P_internal_data) const {
  lorentzian_data *d = (lorentzian_data *)P_internal_data;
  return d->P[c][0] ? 1 : 0;
}

realnum *lorentzian_susceptibility::cinternal_notowned_ptr(int inotowned, component c, int cmp,
                                                           int n, void *P_internal_data) const {
  lorentzian_data *d = (lorentzian_data *)P_internal_data;
  (void)inotowned; // always = 0
  if (!d || !d->P[c][cmp]) return NULL;
  return d->P[c][cmp] + n;
}

std::complex<realnum> lorentzian_susceptibility::chi1(realnum freq, realnum sigma) {
  if (no_omega_0_denominator) {
    // Drude model
    return sigma * omega_0 * omega_0 / std::complex<realnum>(-freq * freq, -gamma * freq);
  }
  else {
    // Standard Lorentzian model
    return sigma * omega_0 * omega_0 /
           std::complex<realnum>(omega_0 * omega_0 - freq * freq, -gamma * freq);
  }
}

void lorentzian_susceptibility::dump_params(h5file *h5f, size_t *start) {
  size_t num_params = 5;
  size_t params_dims[1] = {num_params};
  realnum params_data[] = {4, (realnum)get_id(), omega_0, gamma, (realnum)no_omega_0_denominator};
  h5f->write_chunk(1, start, params_dims, params_data);
  *start += num_params;
}

void noisy_lorentzian_susceptibility::update_P(realnum *W[NUM_FIELD_COMPONENTS][2],
                                               realnum *W_prev[NUM_FIELD_COMPONENTS][2], realnum dt,
                                               const grid_volume &gv, void *P_internal_data) const {
  lorentzian_susceptibility::update_P(W, W_prev, dt, gv, P_internal_data);
  lorentzian_data *d = (lorentzian_data *)P_internal_data;

  const realnum g2pi = gamma * 2 * pi;
  const realnum w2pi = omega_0 * 2 * pi;
  const realnum amp = w2pi * noise_amp * sqrt(g2pi) * dt * dt / (1 + g2pi * dt / 2);
  /* for uniform random numbers in [-amp,amp] below, multiply amp by sqrt(3) */

  FOR_COMPONENTS(c) DOCMP2 {
    if (d->P[c][cmp]) {
      const realnum *s = sigma[c][component_direction(c)];
      if (s) {
        realnum *p = d->P[c][cmp];
        LOOP_OVER_VOL_OWNED(gv, c, i) { p[i] += gaussian_random(0, amp * sqrt(s[i])); }
        // for uniform random numbers, use uniform_random(-1,1) * amp * sqrt(s[i])
        // for gaussian random numbers, use gaussian_random(0, amp * sqrt(s[i]))
      }
    }
  }
}

void noisy_lorentzian_susceptibility::dump_params(h5file *h5f, size_t *start) {
  size_t num_params = 6;
  size_t params_dims[1] = {num_params};
  realnum params_data[] = {
      5, (realnum)get_id(), noise_amp, omega_0, gamma, (realnum)no_omega_0_denominator};
  h5f->write_chunk(1, start, params_dims, params_data);
  *start += num_params;
}

gyrotropic_susceptibility::gyrotropic_susceptibility(const vec &bias, realnum omega_0,
                                                     realnum gamma, realnum alpha,
                                                     gyrotropy_model model)
    : omega_0(omega_0), gamma(gamma), alpha(alpha), model(model) {
  // Precalculate g_{ij} = sum_k epsilon_{ijk} b_k, used in update_P.
  // Ignore |b| for Landau-Lifshitz-Gilbert gyrotropy model.
  const vec b = (model == GYROTROPIC_SATURATED) ? bias / abs(bias) : bias;
  memset(gyro_tensor, 0, 9 * sizeof(realnum));
  gyro_tensor[X][Y] = b.z();
  gyro_tensor[Y][X] = -b.z();
  gyro_tensor[Y][Z] = b.x();
  gyro_tensor[Z][Y] = -b.x();
  gyro_tensor[Z][X] = b.y();
  gyro_tensor[X][Z] = -b.y();
}

/* To implement gyrotropic susceptibilities, we track three
   polarization components (e.g. Px, Py, Pz) on EACH of the Yee cell's
   three driving field positions (e.g., Ex, Ey, and Ez), i.e. 9
   numbers per cell.  This takes 3X the memory and runtime compared to
   Lorentzian susceptibility.  The advantage is that during update_P,
   we can directly access the value of P at each update point without
   averaging.  */

typedef struct {
  size_t sz_data;
  size_t ntot;
  int zeroed; // payload is still calloc's zero pages (see init_internal_data)
  realnum *P[NUM_FIELD_COMPONENTS][2][3];
  realnum *P_prev[NUM_FIELD_COMPONENTS][2][3];
  // gyrotropic_field_susceptibility only: its coefficient rows, after P (else NULL)
  realnum *coef[NUM_FIELD_COMPONENTS][GYRO_FIELD_NUM_ROWS];
  realnum data[1];
} gyrotropy_data;

void *gyrotropic_susceptibility::new_internal_data(realnum *W[NUM_FIELD_COMPONENTS][2],
                                                   const grid_volume &gv) const {
  int num = 0;
  FOR_COMPONENTS(c) DOCMP2 {
    if (needs_P(c, cmp, W)) num += 6 * gv.ntot();
  }
  size_t sz = sizeof(gyrotropy_data) + sizeof(realnum) * (num - 1);
  /* calloc, not malloc + memset: a large block comes straight from mmap, so
     its zero pages cost no memory until written.  Under a GPU backend the
     polarization is stepped on the device and this host mirror is only read
     (zeros) for the upload, so it never is -- 6 arrays per component and
     susceptibility over the plasma's chunk, GBs at production sizes. */
  gyrotropy_data *d = (gyrotropy_data *)calloc(1, sz);
  if (d == NULL) meep::abort("%s:%i:out of memory(%lu)", __FILE__, __LINE__, sz);
  d->sz_data = sz;
  d->zeroed = 1;
  return (void *)d;
}

void gyrotropic_susceptibility::init_internal_data(realnum *W[NUM_FIELD_COMPONENTS][2], realnum dt,
                                                   const grid_volume &gv, void *data) const {
  (void)dt; // unused
  gyrotropy_data *d = (gyrotropy_data *)data;
  size_t sz_data = d->sz_data;
  // A fresh block is already zero; clearing it again would commit every page.
  memset(d, 0, d->zeroed ? offsetof(gyrotropy_data, data) : sz_data);
  d->sz_data = sz_data;
  d->ntot = gv.ntot();
  realnum *p = d->data;
  FOR_COMPONENTS(c) DOCMP2 {
    if (needs_P(c, cmp, W)) {
      for (int dd = X; dd < R; dd++) {
        d->P[c][cmp][dd] = p;
        p += d->ntot;
        d->P_prev[c][cmp][dd] = p;
        p += d->ntot;
      }
    }
  }
}

void *gyrotropic_susceptibility::copy_internal_data(void *data) const {
  gyrotropy_data *d = (gyrotropy_data *)data;
  if (!d) return 0;
  gyrotropy_data *dnew = (gyrotropy_data *)malloc(d->sz_data);
  memcpy(dnew, d, d->sz_data);
  dnew->zeroed = 0;
  realnum *p = dnew->data;
  FOR_COMPONENTS(c) DOCMP2 {
    if (d->P[c][cmp][0]) {
      for (int dd = X; dd < R; dd++) {
        dnew->P[c][cmp][dd] = p;
        p += d->ntot;
        dnew->P_prev[c][cmp][dd] = p;
        p += d->ntot;
      }
    }
  }
  return (void *)dnew;
}

bool gyrotropic_susceptibility::needs_P(component c, int cmp,
                                        realnum *W[NUM_FIELD_COMPONENTS][2]) const {
  if (!is_electric(c) && !is_magnetic(c)) return false;
  direction d0 = component_direction(c);
  return (d0 == X || d0 == Y || d0 == Z) && sigma[c][d0] && W[c][cmp];
}

// Similar to the OFFDIAG macro, but without averaging sigma.
#define OFFDIAGW(g, sx, s) (0.25 * (g[i] + g[i - sx] + g[i + s] + g[i + s - sx]))

void gyrotropic_susceptibility::update_P(realnum *W[NUM_FIELD_COMPONENTS][2],
                                         realnum *W_prev[NUM_FIELD_COMPONENTS][2], realnum dt,
                                         const grid_volume &gv, void *P_internal_data) const {
  gyrotropy_data *d = (gyrotropy_data *)P_internal_data;
  const realnum omega2pidt = 2 * pi * omega_0 * dt;
  const realnum g2pidt = 2 * pi * gamma * dt;
  (void)W_prev; // unused;

  switch (model) {
    case GYROTROPIC_LORENTZIAN:
    case GYROTROPIC_DRUDE: {
      const realnum omega0dtsqr = omega2pidt * omega2pidt;
      const realnum gamma1 = (1 - g2pidt / 2);
      const realnum diag = 2 - (model == GYROTROPIC_DRUDE ? 0 : omega0dtsqr);
      const realnum pt = pi * dt;

      // Precalculate 3x3 matrix inverse, exploiting skew symmetry
      const realnum gd = (1 + g2pidt / 2);
      const realnum gx = pt * gyro_tensor[Y][Z];
      const realnum gy = pt * gyro_tensor[Z][X];
      const realnum gz = pt * gyro_tensor[X][Y];
      const realnum invdet = 1.0 / gd / (gd * gd + gx * gx + gy * gy + gz * gz);
      const realnum inv[3][3] = {{invdet * (gd * gd + gx * gx), invdet * (gx * gy + gd * gz),
                                  invdet * (gx * gz - gd * gy)},
                                 {invdet * (gy * gx - gd * gz), invdet * (gd * gd + gy * gy),
                                  invdet * (gy * gz + gd * gx)},
                                 {invdet * (gz * gx + gd * gy), invdet * (gz * gy - gd * gx),
                                  invdet * (gd * gd + gz * gz)}};

      FOR_COMPONENTS(c) DOCMP2 {
        if (d->P[c][cmp][0]) {
          const direction d0 = component_direction(c);
          const realnum *w0 = W[c][cmp], *s = sigma[c][d0];

          if (!w0 || !s || (d0 != X && d0 != Y && d0 != Z))
            meep::abort("gyrotropic media require 3D Cartesian fields\n");

          const direction d1 = cycle_direction(gv.dim, d0, 1);
          const direction d2 = cycle_direction(gv.dim, d0, 2);
          const realnum *w1 = W[direction_component(c, d1)][cmp];
          const realnum *w2 = W[direction_component(c, d2)][cmp];
          realnum *p0 = d->P[c][cmp][d0], *pp0 = d->P_prev[c][cmp][d0];
          realnum *p1 = d->P[c][cmp][d1], *pp1 = d->P_prev[c][cmp][d1];
          realnum *p2 = d->P[c][cmp][d2], *pp2 = d->P_prev[c][cmp][d2];
          const ptrdiff_t is = gv.stride(d0) * (is_magnetic(c) ? -1 : +1);
          const ptrdiff_t is1 = gv.stride(d1) * (is_magnetic(c) ? -1 : +1);
          const ptrdiff_t is2 = gv.stride(d2) * (is_magnetic(c) ? -1 : +1);
          realnum r0, r1, r2;

          if (!pp1 || !pp2) meep::abort("gyrotropic media require 3D Cartesian fields\n");
          if (sigma[c][d1] || sigma[c][d2])
            meep::abort("gyrotropic media do not support anisotropic sigma\n");

          LOOP_OVER_VOL_OWNED(gv, c, i) {
            r0 = diag * p0[i] - gamma1 * pp0[i] + omega0dtsqr * s[i] * w0[i] -
                 pt * gyro_tensor[d0][d1] * pp1[i] - pt * gyro_tensor[d0][d2] * pp2[i];
            r1 = diag * p1[i] - gamma1 * pp1[i] +
                 (w1 ? omega0dtsqr * s[i] * OFFDIAGW(w1, is1, is) : 0) -
                 pt * gyro_tensor[d1][d0] * pp0[i] - pt * gyro_tensor[d1][d2] * pp2[i];
            r2 = diag * p2[i] - gamma1 * pp2[i] +
                 (w2 ? omega0dtsqr * s[i] * OFFDIAGW(w2, is2, is) : 0) -
                 pt * gyro_tensor[d2][d1] * pp1[i] - pt * gyro_tensor[d2][d0] * pp0[i];

            pp0[i] = p0[i];
            pp1[i] = p1[i];
            pp2[i] = p2[i];
            p0[i] = inv[d0][d0] * r0 + inv[d0][d1] * r1 + inv[d0][d2] * r2;
            p1[i] = inv[d1][d0] * r0 + inv[d1][d1] * r1 + inv[d1][d2] * r2;
            p2[i] = inv[d2][d0] * r0 + inv[d2][d1] * r1 + inv[d2][d2] * r2;
          }
        }
      }
    } break;

    case GYROTROPIC_SATURATED: {
      const realnum dt2pi = 2 * pi * dt;

      // Precalculate 3x3 matrix inverse, exploiting skew symmetry
      const realnum gd = 0.5;
      const realnum gx = -0.5 * alpha * gyro_tensor[Y][Z];
      const realnum gy = -0.5 * alpha * gyro_tensor[Z][X];
      const realnum gz = -0.5 * alpha * gyro_tensor[X][Y];
      const realnum invdet = 1.0 / gd / (gd * gd + gx * gx + gy * gy + gz * gz);
      const realnum inv[3][3] = {{invdet * (gd * gd + gx * gx), invdet * (gx * gy + gd * gz),
                                  invdet * (gx * gz - gd * gy)},
                                 {invdet * (gy * gx - gd * gz), invdet * (gd * gd + gy * gy),
                                  invdet * (gy * gz + gd * gx)},
                                 {invdet * (gz * gx + gd * gy), invdet * (gz * gy - gd * gx),
                                  invdet * (gd * gd + gz * gz)}};

      FOR_COMPONENTS(c) DOCMP2 {
        if (d->P[c][cmp][0]) {
          const direction d0 = component_direction(c);
          const realnum *w0 = W[c][cmp], *s = sigma[c][d0];

          if (!w0 || !s || (d0 != X && d0 != Y && d0 != Z))
            meep::abort("gyrotropic media require 3D Cartesian fields\n");

          const direction d1 = cycle_direction(gv.dim, d0, 1);
          const direction d2 = cycle_direction(gv.dim, d0, 2);
          const realnum *w1 = W[direction_component(c, d1)][cmp];
          const realnum *w2 = W[direction_component(c, d2)][cmp];
          realnum *p0 = d->P[c][cmp][d0], *pp0 = d->P_prev[c][cmp][d0];
          realnum *p1 = d->P[c][cmp][d1], *pp1 = d->P_prev[c][cmp][d1];
          realnum *p2 = d->P[c][cmp][d2], *pp2 = d->P_prev[c][cmp][d2];
          const ptrdiff_t is = gv.stride(d0) * (is_magnetic(c) ? -1 : +1);
          const ptrdiff_t is1 = gv.stride(d1) * (is_magnetic(c) ? -1 : +1);
          const ptrdiff_t is2 = gv.stride(d2) * (is_magnetic(c) ? -1 : +1);
          realnum r0, r1, r2, q0, q1, q2;

          if (!pp1 || !pp2) meep::abort("gyrotropic media require 3D Cartesian fields\n");
          if (sigma[c][d1] || sigma[c][d2])
            meep::abort("gyrotropic media do not support anisotropic sigma\n");

          LOOP_OVER_VOL_OWNED(gv, c, i) {
            q0 = -omega2pidt * p0[i] + 0.5 * alpha * pp0[i] + dt2pi * s[i] * w0[i];
            q1 = -omega2pidt * p1[i] + 0.5 * alpha * pp1[i] +
                 dt2pi * s[i] * (w1 ? OFFDIAGW(w1, is1, is) : 0);
            q2 = -omega2pidt * p2[i] + 0.5 * alpha * pp2[i] +
                 dt2pi * s[i] * (w2 ? OFFDIAGW(w2, is2, is) : 0);

            r0 =
                0.5 * pp0[i] - g2pidt * p0[i] + gyro_tensor[d0][d1] * q1 + gyro_tensor[d0][d2] * q2;
            r1 =
                0.5 * pp1[i] - g2pidt * p1[i] + gyro_tensor[d1][d2] * q2 + gyro_tensor[d1][d0] * q0;
            r2 =
                0.5 * pp2[i] - g2pidt * p2[i] + gyro_tensor[d2][d0] * q0 + gyro_tensor[d2][d1] * q1;

            pp0[i] = p0[i];
            pp1[i] = p1[i];
            pp2[i] = p2[i];
            p0[i] = inv[d0][d0] * r0 + inv[d0][d1] * r1 + inv[d0][d2] * r2;
            p1[i] = inv[d1][d0] * r0 + inv[d1][d1] * r1 + inv[d1][d2] * r2;
            p2[i] = inv[d2][d0] * r0 + inv[d2][d1] * r1 + inv[d2][d2] * r2;
          }
        }
      }
    } break;
  }
}

void gyrotropic_susceptibility::subtract_P(field_type ft,
                                           realnum *f_minus_p[NUM_FIELD_COMPONENTS][2],
                                           void *P_internal_data) const {
  gyrotropy_data *d = (gyrotropy_data *)P_internal_data;
  field_type ft2 = ft == E_stuff ? D_stuff : B_stuff; // for sources etc.
  size_t ntot = d->ntot;
  FOR_FT_COMPONENTS(ft, ec) DOCMP2 {
    if (d->P[ec][cmp][0]) {
      component dc = field_type_component(ft2, ec);
      if (f_minus_p[dc][cmp]) {
        realnum *p = d->P[ec][cmp][component_direction(ec)];
        realnum *fmp = f_minus_p[dc][cmp];
        for (size_t i = 0; i < ntot; ++i)
          fmp[i] -= p[i];
      }
    }
  }
}

int gyrotropic_susceptibility::num_cinternal_notowned_needed(component c,
                                                             void *P_internal_data) const {
  (void)c;
  (void)P_internal_data;
  return 0;
}

realnum *gyrotropic_susceptibility::cinternal_notowned_ptr(int inotowned, component c, int cmp,
                                                           int n, void *P_internal_data) const {
  gyrotropy_data *d = (gyrotropy_data *)P_internal_data;
  if (!d || !d->P[c][cmp][inotowned]) return NULL;
  return d->P[c][cmp][inotowned] + n;
}

void gyrotropic_susceptibility::dump_params(h5file *h5f, size_t *start) {
  size_t num_params = 9;
  size_t params_dims[1] = {num_params};
  realnum bias[] = {gyro_tensor[Y][Z], gyro_tensor[Z][X], gyro_tensor[X][Y]};
  realnum params_data[] = {8,     (realnum)get_id(), bias[X], bias[Y], bias[Z], omega_0, gamma,
                           alpha, (realnum)model};
  h5f->write_chunk(1, start, params_dims, params_data);
  *start += num_params;
}

bool gyrotropic_susceptibility::internal_layout(std::vector<InternalArrayLayout> &out,
                                                const grid_volume &gv,
                                                void *P_internal_data) const {
  out.clear();
  if (!P_internal_data) return true;
  gyrotropy_data *d = (gyrotropy_data *)P_internal_data;
  const realnum *base = (const realnum *)P_internal_data;
  const size_t ntot = gv.ntot();
  static const char *p_names[3] = {"P_x", "P_y", "P_z"};
  static const char *p_prev_names[3] = {"P_prev_x", "P_prev_y", "P_prev_z"};
  FOR_COMPONENTS(c) DOCMP2 {
    if (!d->P[c][cmp][X]) continue;
    for (int dd = X; dd < R; ++dd) {
      InternalArrayLayout p;
      p.name = p_names[dd];
      p.element_type = InternalArrayLayout::realnum_value;
      p.offset_elements = size_t(d->P[c][cmp][dd] - base);
      p.elements = ntot;
      p.c = c;
      p.cmp = cmp;
      out.push_back(p);
      InternalArrayLayout q = p;
      q.name = p_prev_names[dd];
      q.offset_elements = size_t(d->P_prev[c][cmp][dd] - base);
      out.push_back(q);
    }
  }
  return true;
}

/* ---- gyrotropic_field_susceptibility ------------------------------------- */

gyrotropic_field_susceptibility::gyrotropic_field_susceptibility(realnum omega_0,
                                                                 gyrotropy_model model)
    : gyrotropic_susceptibility(vec(0.0, 0.0, 0.0), omega_0, 0.0, 0.0, model) {
  if (model != GYROTROPIC_DRUDE && model != GYROTROPIC_LORENTZIAN)
    meep::abort("gyrotropic_field_susceptibility supports the Drude and Lorentzian models only\n");
  FOR_COMPONENTS(c) for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) coef[c][k] = NULL;
}

gyrotropic_field_susceptibility::gyrotropic_field_susceptibility(
    const gyrotropic_field_susceptibility &s)
    : gyrotropic_susceptibility(s) {
  FOR_COMPONENTS(c) for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) coef[c][k] = NULL;
  try {
    FOR_COMPONENTS(c) for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) if (s.coef[c][k]) {
        coef[c][k] = new realnum[ntot];
        memcpy(coef[c][k], s.coef[c][k], ntot * sizeof(realnum));
      }
  }
  catch (...) {
    FOR_COMPONENTS(c) for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) {
      delete[] coef[c][k];
      coef[c][k] = NULL;
    }
    throw;
  }
}

gyrotropic_field_susceptibility::~gyrotropic_field_susceptibility() {
  FOR_COMPONENTS(c) for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) delete[] coef[c][k];
}

void gyrotropic_field_susceptibility::clear_rows(component c) {
  FOR_DIRECTIONS(d) {
    delete[] sigma[c][d];
    sigma[c][d] = NULL;
    trivial_sigma[c][d] = true;
  }
  for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) {
    delete[] coef[c][k];
    coef[c][k] = NULL;
  }
}

void gyrotropic_field_susceptibility::clear_rows() { FOR_COMPONENTS(c) clear_rows(c); }

/* Internal data: gyrotropic_susceptibility's P/P_prev block (6 ntot per
   (c, cmp) that needs P), then GYRO_FIELD_NUM_ROWS ntot per component c that
   needs P (keyed to cmp 0: both cmps share one bias and damping). */
void *gyrotropic_field_susceptibility::new_internal_data(realnum *W[NUM_FIELD_COMPONENTS][2],
                                                         const grid_volume &gv) const {
  const size_t ntot = gv.ntot();
  size_t num = 0;
  FOR_COMPONENTS(c) {
    DOCMP2 if (needs_P(c, cmp, W)) num += 6 * ntot;
    if (needs_P(c, 0, W)) num += GYRO_FIELD_NUM_ROWS * ntot;
  }
  const size_t sz = sizeof(gyrotropy_data) + sizeof(realnum) * (num ? num - 1 : 0);
  // calloc: see gyrotropic_susceptibility::new_internal_data
  gyrotropy_data *d = (gyrotropy_data *)calloc(1, sz);
  if (d == NULL) meep::abort("%s:%i:out of memory(%lu)", __FILE__, __LINE__, sz);
  d->sz_data = sz;
  d->zeroed = 1;
  return (void *)d;
}

void gyrotropic_field_susceptibility::init_internal_data(realnum *W[NUM_FIELD_COMPONENTS][2],
                                                         realnum dt, const grid_volume &gv,
                                                         void *data) const {
  gyrotropic_susceptibility::init_internal_data(W, dt, gv, data); // P, P_prev; coef = NULL
  gyrotropy_data *d = (gyrotropy_data *)data;
  realnum *p = d->data;
  FOR_COMPONENTS(c) DOCMP2 if (d->P[c][cmp][X]) p += 6 * d->ntot;
  FOR_COMPONENTS(c) {
    if (!d->P[c][0][X]) continue;
    for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) {
      if (!coef[c][k])
        meep::abort("gyrotropic_field_susceptibility: sigma without coefficient rows\n");
      d->coef[c][k] = p;
      memcpy(p, coef[c][k], d->ntot * sizeof(realnum));
      p += d->ntot;
    }
  }
  if ((char *)p > (char *)d + d->sz_data)
    meep::abort("gyrotropic_field_susceptibility: internal data overflow\n");
}

void *gyrotropic_field_susceptibility::copy_internal_data(void *data) const {
  gyrotropy_data *d = (gyrotropy_data *)data;
  if (!d) return 0;
  gyrotropy_data *dnew = (gyrotropy_data *)gyrotropic_susceptibility::copy_internal_data(data);
  FOR_COMPONENTS(c) for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) {
      dnew->coef[c][k] = d->coef[c][k] ? dnew->data + (d->coef[c][k] - d->data) : NULL;
    }
  return (void *)dnew;
}

bool gyrotropic_field_susceptibility::internal_layout(std::vector<InternalArrayLayout> &out,
                                                      const grid_volume &gv,
                                                      void *P_internal_data) const {
  if (!gyrotropic_susceptibility::internal_layout(out, gv, P_internal_data)) return false;
  if (!P_internal_data) return true;
  gyrotropy_data *d = (gyrotropy_data *)P_internal_data;
  const realnum *base = (const realnum *)P_internal_data;
  static const char *names[GYRO_FIELD_NUM_ROWS] = {"b_x", "b_y", "b_z", "gamma_perp",
                                                   "gamma_par"};
  FOR_COMPONENTS(c) for (int k = 0; k < GYRO_FIELD_NUM_ROWS; ++k) {
      if (!d->coef[c][k]) continue;
      InternalArrayLayout row;
      row.name = names[k];
      row.element_type = InternalArrayLayout::realnum_value;
      row.offset_elements = size_t(d->coef[c][k] - base);
      row.elements = gv.ntot();
      row.c = c;
      row.cmp = 0;
      out.push_back(row);
    }
  return true;
}

/* Per-point version of gyrotropic_susceptibility::update_P (Drude/Lorentzian).
   In the local frame (d0, d1, d2) of the component being updated, a cyclic
   permutation of (X, Y, Z), with q the bias in that frame:

     M P+ = r,   M = S - pi dt g,   S = I + pi dt Gamma,   (g v) = v x q
     r = diag P - P- + pi dt Gamma P- - pi dt g P- + (2 pi omega_0 dt)^2 sigma W

   Because the axis of the skew part g is q itself, M splits along q and across
   it, which gives the inverse in closed form:

     M^-1 r = (s_perp r + pi dt (r x q)) / (s_perp^2 + kappa^2)
              + (1/s_par - s_perp / (s_perp^2 + kappa^2)) q (q.r) / |q|^2,
     s_perp = 1 + pi dt gamma_perp,  s_par = 1 + pi dt gamma_par,  kappa = pi dt |q|.

   For gamma_par == gamma_perp this is exactly gyrotropic_susceptibility's
   precomputed inverse, and for q = 0 it is r / s_perp.

   Off-diagonal drive (link weights).  The stock gyrotropic update drives the
   cross components of P at point i with sigma_i times the 4-point average of
   the other component's W.  The discrete susceptibility then couples
   E_d(j) -> P_c(i) with sigma_i but E_c(i) -> P_d(j) with sigma_j: wherever
   sigma varies the coupling is not Hermitian, and near the cyclotron resonance
   (|chi| ~ 1/gamma) that non-reciprocal part outruns the damping and the
   fields grow (TIER0_PLASMA_MEDIUM_NOTES.md, "Open issue: gyrotropic
   instability at sigma gradients").  Here each of the 4 stencil neighbours n
   is weighted by sqrt(sigma_i sigma_n) instead.  The coupling matrix is then
   S^1/2 Y S^1/2, a congruence of the unit-sigma operator Y, so it is
   Hermitian (lossless) and passive wherever Y is (exactly so for a uniform
   bias).  sqrt(s s) == s in IEEE arithmetic, so a uniform region is the stock
   update up to the order of rounding.  At a face the links to sigma = 0
   vanish: the change is confined to the half cell either side.  The diagonal
   drive keeps sigma_i.  Needs sigma >= 0, which the fill enforces.
   nvidia_polarization.cu (gyrotropic_field_update_kernel) mirrors this. */
static inline realnum gyro_link_drive(const realnum *w, const realnum *sn, realnum si, ptrdiff_t i,
                                      ptrdiff_t sx, ptrdiff_t s) {
  if (!sn) return 0; // the cross component has no sigma in this chunk: no links
  return 0.25 * (std::sqrt(si * sn[i]) * w[i] + std::sqrt(si * sn[i - sx]) * w[i - sx] +
                 std::sqrt(si * sn[i + s]) * w[i + s] +
                 std::sqrt(si * sn[i + s - sx]) * w[i + s - sx]);
}

void gyrotropic_field_susceptibility::update_P(realnum *W[NUM_FIELD_COMPONENTS][2],
                                               realnum *W_prev[NUM_FIELD_COMPONENTS][2],
                                               realnum dt, const grid_volume &gv,
                                               void *P_internal_data) const {
  gyrotropy_data *d = (gyrotropy_data *)P_internal_data;
  (void)W_prev; // unused
  const realnum omega2pidt = 2 * pi * omega_0 * dt;
  const realnum omega0dtsqr = omega2pidt * omega2pidt;
  const realnum diag = 2 - (model == GYROTROPIC_DRUDE ? 0 : omega0dtsqr);
  const realnum pt = pi * dt;
  if (gv.dim == Dcyl) meep::abort("gyrotropic media require Cartesian coordinates\n");

  FOR_COMPONENTS(c) DOCMP2 {
    if (!d->P[c][cmp][0]) continue;
    const direction d0 = component_direction(c);
    const realnum *w0 = W[c][cmp], *s = sigma[c][d0];
    if (!w0 || !s || (d0 != X && d0 != Y && d0 != Z))
      meep::abort("gyrotropic media require 3D Cartesian fields\n");

    const direction d1 = cycle_direction(gv.dim, d0, 1);
    const direction d2 = cycle_direction(gv.dim, d0, 2);
    const component c1 = direction_component(c, d1), c2 = direction_component(c, d2);
    const realnum *w1 = W[c1][cmp];
    const realnum *w2 = W[c2][cmp];
    // sigma of the cross components at their own points: the link weights
    const realnum *sn1 = sigma[c1][d1], *sn2 = sigma[c2][d2];
    realnum *p0 = d->P[c][cmp][d0], *pp0 = d->P_prev[c][cmp][d0];
    realnum *p1 = d->P[c][cmp][d1], *pp1 = d->P_prev[c][cmp][d1];
    realnum *p2 = d->P[c][cmp][d2], *pp2 = d->P_prev[c][cmp][d2];
    const ptrdiff_t is = gv.stride(d0) * (is_magnetic(c) ? -1 : +1);
    const ptrdiff_t is1 = gv.stride(d1) * (is_magnetic(c) ? -1 : +1);
    const ptrdiff_t is2 = gv.stride(d2) * (is_magnetic(c) ? -1 : +1);

    if (!pp1 || !pp2) meep::abort("gyrotropic media require 3D Cartesian fields\n");
    if (sigma[c][d1] || sigma[c][d2])
      meep::abort("gyrotropic media do not support anisotropic sigma\n");

    // bias rows in the local frame: q0 along d0, q1 along d1, q2 along d2
    const realnum *bq[3] = {coef[c][GYRO_FIELD_BX + (d0 - X)], coef[c][GYRO_FIELD_BX + (d1 - X)],
                            coef[c][GYRO_FIELD_BX + (d2 - X)]};
    const realnum *gperp = coef[c][GYRO_FIELD_GAMMA_PERP];
    const realnum *gpar = coef[c][GYRO_FIELD_GAMMA_PAR];
    if (!bq[0] || !bq[1] || !bq[2] || !gperp || !gpar)
      meep::abort("gyrotropic_field_susceptibility: sigma without coefficient rows\n");

    LOOP_OVER_VOL_OWNED(gv, c, i) {
      const realnum q0 = bq[0][i], q1 = bq[1][i], q2 = bq[2][i];
      const realnum q2sum = q0 * q0 + q1 * q1 + q2 * q2;
      const realnum ga = gperp[i], gb = gpar[i];
      const realnum P0 = p0[i], P1 = p1[i], P2 = p2[i];
      const realnum Q0 = pp0[i], Q1 = pp1[i], Q2 = pp2[i];

      // Gamma P- = gamma_perp P- + (gamma_par - gamma_perp) q (q.P-) / |q|^2
      const realnum qdotQ = q0 * Q0 + q1 * Q1 + q2 * Q2;
      const realnum dg = q2sum > 0 ? (gb - ga) * qdotQ / q2sum : 0;
      const realnum G0 = ga * Q0 + dg * q0;
      const realnum G1 = ga * Q1 + dg * q1;
      const realnum G2 = ga * Q2 + dg * q2;

      const realnum si = s[i];
      // the drive sigma W, its cross terms link-weighted
      const realnum u1 = w1 ? gyro_link_drive(w1, sn1, si, i, is1, is) : 0;
      const realnum u2 = w2 ? gyro_link_drive(w2, sn2, si, i, is2, is) : 0;
      // r = diag P - P- + pt Gamma P- - pt (P- x q) + omega0dtsqr u
      const realnum r0 =
          diag * P0 - Q0 + pt * G0 - pt * (Q1 * q2 - Q2 * q1) + omega0dtsqr * si * w0[i];
      const realnum r1 = diag * P1 - Q1 + pt * G1 - pt * (Q2 * q0 - Q0 * q2) + omega0dtsqr * u1;
      const realnum r2 = diag * P2 - Q2 + pt * G2 - pt * (Q0 * q1 - Q1 * q0) + omega0dtsqr * u2;

      // P+ = M^-1 r
      const realnum sp = 1 + pt * ga, sa = 1 + pt * gb;
      const realnum inv_den = 1 / (sp * sp + pt * pt * q2sum);
      const realnum qdotr = q0 * r0 + q1 * r1 + q2 * r2;
      const realnum par = q2sum > 0 ? (1 / sa - sp * inv_den) * qdotr / q2sum : 0;
      pp0[i] = P0;
      pp1[i] = P1;
      pp2[i] = P2;
      p0[i] = inv_den * (sp * r0 + pt * (r1 * q2 - r2 * q1)) + par * q0;
      p1[i] = inv_den * (sp * r1 + pt * (r2 * q0 - r0 * q2)) + par * q1;
      p2[i] = inv_den * (sp * r2 + pt * (r0 * q1 - r1 * q0)) + par * q2;
    }
  }
}

void gyrotropic_field_susceptibility::dump_params(h5file *h5f, size_t *start) {
  size_t num_params = GYRO_FIELD_DUMP_PARAMS + 1;
  size_t params_dims[1] = {num_params};
  realnum params_data[] = {(realnum)GYRO_FIELD_DUMP_PARAMS, (realnum)get_id(), omega_0,
                           (realnum)model};
  h5f->write_chunk(1, start, params_dims, params_data);
  *start += num_params;
}

} // namespace meep

namespace meep {

/* The Lorentzian family's internal blob is
     { size_t sz_data; size_t ntot; realnum *P[c][cmp]; realnum *P_prev[c][cmp];
       realnum data[]; }
   with P and P_prev laid out consecutively, 2*ntot realnums per (c, cmp) that
   needs P. Offsets are reported in realnum units from the blob start, which is
   the convention the halo plans already use for polarization internals.

   Derived from the pointers the object itself computed rather than recomputed
   from the layout rule: if the two ever disagree, the object is right and this
   is wrong, and tests/descriptors.cpp asserts they agree. */
bool lorentzian_susceptibility::internal_layout(std::vector<InternalArrayLayout> &out,
                                                const grid_volume &gv,
                                                void *P_internal_data) const {
  out.clear();
  if (!P_internal_data) return true; // no state allocated: an empty layout is correct
  lorentzian_data *d = (lorentzian_data *)P_internal_data;
  const realnum *base = (const realnum *)P_internal_data;
  const size_t ntot = gv.ntot();
  FOR_COMPONENTS(c) DOCMP2 {
    if (!d->P[c][cmp]) continue;
    InternalArrayLayout p;
    p.name = "P";
    p.element_type = InternalArrayLayout::realnum_value;
    p.offset_elements = size_t(d->P[c][cmp] - base);
    p.elements = ntot;
    p.c = c;
    p.cmp = cmp;
    out.push_back(p);
    InternalArrayLayout q = p;
    q.name = "P_prev";
    q.offset_elements = size_t(d->P_prev[c][cmp] - base);
    out.push_back(q);
  }
  return true;
}

} // namespace meep
