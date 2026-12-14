// Fused 3-D Yee updates for independent, static isotropic scenes and array shots.
// The same cell recurrence runs on the CPU and in CUDA. Arrays are component-major.
#include <algorithm>
#include <cstddef>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define CELL __device__ __forceinline__
#else
#include <omp.h>
#define CELL inline
#endif

struct Layout {
    int nx, ny, nz, scenes, beams, antennas, path_length, samples, stride, pml, emitter_x0, emitter_x1;
    std::size_t slab_offsets[4];
    double courant, direction[3];
};

struct Buffers {
    void *electric, *magnetic, *electric_history, *magnetic_history;
    const void *decay, *drive, *profiles, *source, *weights;
    const int *emitters, *paths;
    void *output;
};

template<typename T, bool electric, int axis>
CELL void derivative(const Layout& g, const T* field, T* history, const T* profiles,
                     int shot, int cell, int x, int y, int z, int coord, int extent,
                     int offset, int volume, int profile_width,
                     T& first, T& second) {
    constexpr int tangent1 = (axis + 1) % 3;
    constexpr int tangent2 = (axis + 2) % 3;
    const T* f1 = field + std::size_t(tangent1) * volume;
    const T* f2 = field + std::size_t(tangent2) * volume;
    first = second = 0;
    if (electric ? coord > 0 : coord < extent - 1) {
        const int low = electric ? cell - offset : cell;
        const int high = electric ? cell : cell + offset;
        first = f1[high] - f1[low];
        second = f2[high] - f2[low];
    }
    const int base = ((electric ? 0 : 3) + axis) * 2 * profile_width + coord;
    const T c = profiles[base + profile_width];
    if (c != T(0)) {
        const T b = profiles[base];
        // Pack the low and high face together along their normal axis.
        // Each axis keeps independent histories where two or three slabs overlap.
        const int depth = coord < g.pml ? coord : coord - extent + 2 * g.pml;
        int slab_cell;
        if constexpr (axis == 0) slab_cell = (depth * g.ny + y) * g.nz + z;
        if constexpr (axis == 1) slab_cell = (x * (2 * g.pml) + depth) * g.nz + z;
        if constexpr (axis == 2) slab_cell = (x * g.ny + y) * (2 * g.pml) + depth;
        T* h1 = history + 2 * (shot * g.slab_offsets[3] + g.slab_offsets[axis]) + slab_cell;
        T* h2 = h1 + (g.slab_offsets[axis + 1] - g.slab_offsets[axis]);
        *h1 = b * *h1 + c * first;
        *h2 = b * *h2 + c * second;
        first += *h1;
        second += *h2;
    }
}

template<typename T, bool electric>
CELL void update_cell(const Layout& g, const Buffers& a, int shot, int cell, int x, int y, int z, int step) {
    const int volume = g.nx * g.ny * g.nz;
    const int max_xy = g.nx > g.ny ? g.nx : g.ny;
    const int width = max_xy > g.nz ? max_xy : g.nz;
    const std::size_t field_base = std::size_t(shot) * 3 * volume;
    const T* source_field = static_cast<const T*>(electric ? a.magnetic : a.electric) + field_base;
    T* out = static_cast<T*>(electric ? a.electric : a.magnetic) + field_base + cell;
    T* history = static_cast<T*>(electric ? a.electric_history : a.magnetic_history);
    const T* profiles = static_cast<const T*>(a.profiles);
    T xy, xz, yz_diff, yx, zx, zy;
    derivative<T,electric,0>(g, source_field, history, profiles, shot, cell, x, y, z, x, g.nx,
                             g.ny * g.nz, volume, width, xy, xz);
    derivative<T,electric,1>(g, source_field, history, profiles, shot, cell, x, y, z, y, g.ny,
                             g.nz, volume, width, yz_diff, yx);
    derivative<T,electric,2>(g, source_field, history, profiles, shot, cell, x, y, z, z, g.nz,
                             1, volume, width, zx, zy);
    const T curl[3] = {yz_diff - zy, zx - xz, xy - yx};
    if constexpr (electric) {
        const std::size_t material = std::size_t(shot / g.beams) * volume + cell;
        const T decay = static_cast<const T*>(a.decay)[material];
        const T drive = static_cast<const T*>(a.drive)[material];
        for (int k = 0; k < 3; ++k)
            out[k * volume] = decay * out[k * volume] + drive * curl[k];
        if (x >= g.emitter_x0 && x < g.emitter_x1) {
            const int antenna = a.emitters[cell - g.emitter_x0 * g.ny * g.nz];
            if (antenna < 0) return;
            const std::size_t index = (std::size_t(step) * g.beams + shot % g.beams) * g.antennas + antenna;
            const T pulse = static_cast<const T*>(a.source)[index];
            for (int k = 0; k < 3; ++k)
                out[k * volume] += pulse * T(g.direction[k]);
        }
    } else {
        for (int k = 0; k < 3; ++k) out[k * volume] -= T(g.courant) * curl[k];
    }
}

template<typename T>
CELL void receive(const Layout& g, const Buffers& a, int shot, int antenna, int sample) {
    const int volume = g.nx * g.ny * g.nz;
    const T* field = static_cast<const T*>(a.electric) + std::size_t(shot) * 3 * volume;
    T voltage = 0;
    for (int j = 0; j < g.path_length; ++j) {
        const int path = antenna * g.path_length + j;
        const int cell = a.paths[path];
        T projected = 0;
        for (int k = 0; k < 3; ++k) projected += field[k * volume + cell] * T(g.direction[k]);
        voltage += projected * static_cast<const T*>(a.weights)[path];
    }
    const std::size_t trace = std::size_t(shot) * g.antennas + antenna;
    static_cast<T*>(a.output)[trace * g.samples + sample] = voltage;
}

#ifdef __CUDACC__
template<typename T, bool electric>
__global__ void half_step(Layout g, Buffers a, int step) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell < g.nx * g.ny * g.nz) {
        const int x = cell / (g.ny * g.nz);
        const int yz = cell - x * (g.ny * g.nz);
        const int y = yz / g.nz, z = yz - y * g.nz;
        update_cell<T,electric>(g, a, blockIdx.y, cell, x, y, z, step);
    }
}

template<typename T>
__global__ void gather(Layout g, Buffers a, int sample) {
    const int trace = blockIdx.x * blockDim.x + threadIdx.x;
    if (trace < g.scenes * g.beams * g.antennas)
        receive<T>(g, a, trace / g.antennas, trace % g.antennas, sample);
}
#else
template<typename T, bool electric>
void half_step(const Layout& g, const Buffers& a, int shot, int step) {
    for (int x = 0; x < g.nx; ++x) {
        for (int y = 0; y < g.ny; ++y) {
            const int row = (x * g.ny + y) * g.nz;
            for (int z = 0; z < g.nz; ++z)
                update_cell<T,electric>(g, a, shot, row + z, x, y, z, step);
        }
    }
}
#endif

template<typename T>
int simulate(const Layout& g, const Buffers& a, void* stream_ptr) {
    const int shots = g.scenes * g.beams, volume = g.nx * g.ny * g.nz;
    const int steps = 1 + (g.samples - 1) * g.stride;
#ifdef __CUDACC__
    const auto stream = static_cast<cudaStream_t>(stream_ptr);
    const dim3 grid((volume + 255) / 256, shots);
    for (int step = 0; step < steps; ++step) {
        half_step<T,true><<<grid,256,0,stream>>>(g, a, step);
        half_step<T,false><<<grid,256,0,stream>>>(g, a, step);
        if (step % g.stride == 0)
            gather<T><<<(shots * g.antennas + 127) / 128,128,0,stream>>>(g, a, step / g.stride);
    }
    return static_cast<int>(cudaGetLastError());
#else
    const int threads = std::min(shots, omp_get_max_threads());
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int shot = 0; shot < shots; ++shot) {
        for (int step = 0; step < steps; ++step) {
            half_step<T,true>(g, a, shot, step);
            half_step<T,false>(g, a, shot, step);
            if (step % g.stride == 0)
                for (int ant = 0; ant < g.antennas; ++ant) receive<T>(g, a, shot, ant, step / g.stride);
        }
    }
    return 0;
#endif
}

extern "C" int rf_simulate(const Layout* layout, const Buffers* buffers, int bytes, void* stream) {
    return bytes == 4 ? simulate<float>(*layout, *buffers, stream)
                      : simulate<double>(*layout, *buffers, stream);
}

#ifndef __CUDACC__
#include <vector>

// The adjoint impulse at lag t maps a perturbation just after an E update
// to the voltage t steps later. Transpose the two curls in reverse order.
// PML convolutions have the same b,c recurrence when traversed backwards.
template<typename T, bool electric, int axis>
inline void transpose_axis(const Layout& g, T* dest, const T* u, T* history,
                           const T* profiles, int cell, int x, int y, int z,
                           int coord, int extent, int offset, int volume, int width) {
    if (electric ? coord == 0 : coord == extent-1) return;
    constexpr int k1 = (axis+1)%3, k2 = (axis+2)%3;
    T first = u[k2], second = -u[k1];
    const int base = ((electric ? 0 : 3) + axis)*2*width + coord;
    const T c = profiles[base+width];
    if (c != T(0)) {
        const int d = coord < g.pml ? coord : coord - extent + 2*g.pml;
        int pos;
        if constexpr (axis == 0) pos = (d*g.ny + y)*g.nz + z;
        if constexpr (axis == 1) pos = (x*2*g.pml + d)*g.nz + z;
        if constexpr (axis == 2) pos = (x*g.ny + y)*2*g.pml + d;
        T* h1 = history + 2*g.slab_offsets[axis] + pos;
        T* h2 = h1 + (g.slab_offsets[axis+1]-g.slab_offsets[axis]);
        *h1 = profiles[base]*(*h1) + c*first;
        *h2 = profiles[base]*(*h2) + c*second;
        first += *h1;
        second += *h2;
    }
    const int hi = electric ? cell : cell+offset;
    const int lo = hi-offset;
    dest[k1*volume+hi] += first;
    dest[k1*volume+lo] -= first;
    dest[k2*volume+hi] += second;
    dest[k2*volume+lo] -= second;
}

template<typename T, bool electric>
void transpose_step(const Layout& g, const Buffers& a, T* dest, T* adj, T* history) {
    const int n = g.nx*g.ny*g.nz;
    const int width = std::max({g.nx,g.ny,g.nz});
    const T* profile = static_cast<const T*>(a.profiles);
    for (int x=0; x<g.nx; ++x)
        for (int y=0; y<g.ny; ++y)
            for (int z=0; z<g.nz; ++z) {
                const int i = (x*g.ny+y)*g.nz+z;
                const T factor = electric ? static_cast<const T*>(a.drive)[i] : -T(g.courant);
                T u[3];
                for (int k=0; k<3; ++k) {
                    u[k] = factor*adj[k*n+i];
                    if constexpr (electric) adj[k*n+i] *= static_cast<const T*>(a.decay)[i];
                }
                transpose_axis<T,electric,0>(g,dest,u,history,profile,i,x,y,z,x,g.nx,g.ny*g.nz,n,width);
                transpose_axis<T,electric,1>(g,dest,u,history,profile,i,x,y,z,y,g.ny,g.nz,n,width);
                transpose_axis<T,electric,2>(g,dest,u,history,profile,i,x,y,z,z,g.nz,1,n,width);
            }
}

template<typename T>
void impulse_fields(const Layout& g, const Buffers& a, const int* cells, int count,
                    int first, int receivers, T* output) {
    const int steps = 1 + (g.samples-1)*g.stride, n = g.nx*g.ny*g.nz;
    const int threads = std::min(receivers+1, omp_get_max_threads());
    #pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int r=-1; r<receivers; ++r) {
        const auto size = 2*g.slab_offsets[3];
        std::vector<T> work(6*n+2*size);
        T *e = work.data(), *h = e+3*n, *eh = h+3*n, *hh = eh+size;
        Buffers local = a;
        local.electric=e; local.magnetic=h;
        local.electric_history=eh; local.magnetic_history=hh;
        if (r >= 0)
            for (int j=0; j<g.path_length; ++j) {
                int path = (r+first)*g.path_length+j;
                for (int k=0; k<3; ++k)
                    e[k*n+a.paths[path]] += static_cast<const T*>(a.weights)[path]*T(g.direction[k]);
            }
        for (int t=0; t<steps; ++t) {
            if (r < 0) {
                half_step<T,true>(g,local,0,t);
                half_step<T,false>(g,local,0,t);
                if (t % g.stride == 0)
                    for (int ant=0; ant<g.antennas; ++ant) receive<T>(g,local,0,ant,t/g.stride);
            } else if (t) {
                transpose_step<T,true>(g,local,h,e,eh);
                transpose_step<T,false>(g,local,e,h,hh);
            }
            T* out = output + ((std::size_t(r+1)*steps+t)*3)*count;
            for (int k=0; k<3; ++k)
                for (int j=0; j<count; ++j) out[k*count+j] = e[k*n+cells[j]];
        }
    }
}

extern "C" void rf_impulses(const Layout* g, const Buffers* a, int bytes, const int* cells,
                            int count, int first, int receivers, void* output) {
    if (bytes == 4) impulse_fields<float>(*g,*a,cells,count,first,receivers,static_cast<float*>(output));
    else impulse_fields<double>(*g,*a,cells,count,first,receivers,static_cast<double*>(output));
}
#endif

#ifndef __CUDACC__
// A single reverse sweep contracts the full material Jacobian with the
// waveform residual. Store E only at the requested cells, including E(-1)=0.
template<typename T>
void loss_gradient(const Layout& g, const Buffers& a, const int* cells, int count,
                   const T* target, T* tape, T* gradient) {
    const int steps = 1 + (g.samples-1)*g.stride, n = g.nx*g.ny*g.nz;
    const auto stride = std::size_t(3)*count;
    auto* e = static_cast<T*>(a.electric);
    auto* h = static_cast<T*>(a.magnetic);
    auto* eh = static_cast<T*>(a.electric_history);
    auto* hh = static_cast<T*>(a.magnetic_history);
    for (int t=0; t<steps; ++t) {
        half_step<T,true>(g,a,0,t);
        half_step<T,false>(g,a,0,t);
        if (t % g.stride == 0)
            for (int i=0; i<g.antennas; ++i) receive<T>(g,a,0,i,t/g.stride);
        for (int k=0; k<3; ++k)
            for (int j=0; j<count; ++j) tape[(t+1)*stride+k*count+j] = e[k*n+cells[j]];
    }
    std::fill_n(e,3*n,T(0));
    std::fill_n(h,3*n,T(0));
    std::fill_n(eh,2*g.slab_offsets[3],T(0));
    std::fill_n(hh,2*g.slab_offsets[3],T(0));
    for (int t=steps-1; t>=0; --t) {
        transpose_step<T,false>(g,a,e,h,hh);
        if (t % g.stride == 0)
            for (int i=0; i<g.antennas; ++i) {
                int sample = i*g.samples + t/g.stride;
                T residual = static_cast<const T*>(a.output)[sample]-target[sample];
                for (int j=0; j<g.path_length; ++j) {
                    int path = i*g.path_length+j;
                    T value = residual*static_cast<const T*>(a.weights)[path];
                    for (int k=0; k<3; ++k) e[k*n+a.paths[path]] += value*T(g.direction[k]);
                }
            }
        for (int k=0; k<3; ++k) {
            const T* p = tape+t*stride+k*count;
            for (int j=0; j<count; ++j) {
                const T adj = e[k*n+cells[j]];
                gradient[j] += adj*(p[j]-p[stride+j]);
                gradient[j+count] -= adj*(p[j]+p[stride+j]);
            }
        }
        transpose_step<T,true>(g,a,h,e,eh);
    }
}

extern "C" void rf_gradient(const Layout* g, const Buffers* a, int bytes, const int* cells,
                            int count, const void* target, void* tape, void* gradient) {
    if (bytes == 4) loss_gradient<float>(*g,*a,cells,count,static_cast<const float*>(target),
                                        static_cast<float*>(tape),static_cast<float*>(gradient));
    else loss_gradient<double>(*g,*a,cells,count,static_cast<const double*>(target),
                               static_cast<double*>(tape),static_cast<double*>(gradient));
}
#endif
