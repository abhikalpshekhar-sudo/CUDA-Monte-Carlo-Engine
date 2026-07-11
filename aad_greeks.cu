#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>

static void check_cuda(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(err));
    }
}
#endif

enum OptionType {
    ASIAN = 0,
    LOOKBACK = 1,
    BARRIER = 2,
};

struct Config {
    double spot = 100.0;
    double strike = 100.0;
    double rate = 0.03;
    double sigma = 0.20;
    double maturity = 1.0;
    double barrier = 80.0;
    double barrier_width = 2.0;
    int steps = 64;
    int paths = 200000;
    int threads = 8;
    int option_type = ASIAN;
    bool use_gpu = false;
};

struct Totals {
    double price = 0.0;
    double delta = 0.0;
    double vega = 0.0;
    double rho = 0.0;
    double price_sq = 0.0;
    double delta_sq = 0.0;
    double vega_sq = 0.0;
    double rho_sq = 0.0;
};

static const char* option_name(int type) {
    if (type == ASIAN) return "asian";
    if (type == LOOKBACK) return "lookback";
    if (type == BARRIER) return "barrier";
    return "unknown";
}

static double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

static double sigmoid(double x) {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

static double bs_call_price(const Config& c) {
    const double vol_sqrt_t = c.sigma * std::sqrt(c.maturity);
    const double d1 = (std::log(c.spot / c.strike)
        + (c.rate + 0.5 * c.sigma * c.sigma) * c.maturity) / vol_sqrt_t;
    const double d2 = d1 - vol_sqrt_t;
    return c.spot * normal_cdf(d1)
        - c.strike * std::exp(-c.rate * c.maturity) * normal_cdf(d2);
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void add_squares(Totals& x) {
    x.price_sq = x.price * x.price;
    x.delta_sq = x.delta * x.delta;
    x.vega_sq = x.vega * x.vega;
    x.rho_sq = x.rho * x.rho;
}

static Totals one_path_cpu(const Config& c, std::mt19937_64& rng) {
    const double dt = c.maturity / c.steps;
    const double sqrt_dt = std::sqrt(dt);
    const double drift = (c.rate - 0.5 * c.sigma * c.sigma) * dt;
    const double disc = std::exp(-c.rate * c.maturity);

    std::normal_distribution<double> norm(0.0, 1.0);
    std::vector<double> spot(c.steps + 1);
    spot[0] = c.spot;

    for (int i = 0; i < c.steps; ++i) {
        const double inc = drift + c.sigma * sqrt_dt * norm(rng);
        spot[i + 1] = spot[i] * std::exp(inc);
    }

    Totals out;
    bool active = false;
    int active_index = -1;
    double survival = 0.0;
    double call = 0.0;

    if (c.option_type == ASIAN) {
        double average = 0.0;
        for (int i = 1; i <= c.steps; ++i) {
            average += spot[i];
        }
        average /= c.steps;

        const double intrinsic = std::max(average - c.strike, 0.0);
        out.price = disc * intrinsic;
        active = intrinsic > 0.0;
    } else if (c.option_type == LOOKBACK) {
        int max_index = 1;
        for (int i = 2; i <= c.steps; ++i) {
            if (spot[i] > spot[max_index]) {
                max_index = i;
            }
        }

        const double intrinsic = std::max(spot[max_index] - c.strike, 0.0);
        out.price = disc * intrinsic;
        active = intrinsic > 0.0;
        active_index = max_index;
    } else if (c.option_type == BARRIER) {
        call = std::max(spot[c.steps] - c.strike, 0.0);
        survival = 1.0;
        for (int i = 1; i <= c.steps; ++i) {
            survival *= sigmoid((spot[i] - c.barrier) / c.barrier_width);
        }

        out.price = disc * call * survival;
        active = call > 0.0 && survival > 0.0;
    } else {
        throw std::runtime_error("unknown option type");
    }

    double adj_rate = -c.maturity * out.price;

    // Reverse-mode adjoint sweep through the lognormal path updates.
    double adj_sigma = 0.0;
    double carry = 0.0;
    for (int i = c.steps - 1; i >= 0; --i) {
        const int j = i + 1;
        double payoff_adj = 0.0;
        if (active && c.option_type == ASIAN) {
            payoff_adj = disc / c.steps;
        } else if (active && c.option_type == LOOKBACK && j == active_index) {
            payoff_adj = disc;
        } else if (active && c.option_type == BARRIER) {
            if (j == c.steps) {
                payoff_adj += disc * survival;
            }
            const double h = sigmoid((spot[j] - c.barrier) / c.barrier_width);
            payoff_adj += disc * call * survival * (1.0 - h) / c.barrier_width;
        }

        const double adj_next = carry + payoff_adj;
        const double exp_inc = spot[j] / spot[i];
        const double z_from_path = (std::log(exp_inc) - drift) / (c.sigma * sqrt_dt);
        adj_rate += adj_next * spot[i + 1] * dt;
        adj_sigma += adj_next * spot[i + 1] * (-c.sigma * dt + sqrt_dt * z_from_path);
        carry = adj_next * exp_inc;
    }

    out.delta = carry;
    out.vega = adj_sigma;
    out.rho = adj_rate;
    add_squares(out);
    return out;
}

static Totals run_cpu(const Config& c) {
    const int n_threads = std::max(1, c.threads);
    std::vector<Totals> partial(n_threads);
    std::vector<std::thread> workers;

    const auto worker = [&](int tid) {
        const int begin = (c.paths * tid) / n_threads;
        const int end = (c.paths * (tid + 1)) / n_threads;
        std::mt19937_64 rng(splitmix64(1234ULL + static_cast<uint64_t>(tid)));

        Totals local;
        for (int p = begin; p < end; ++p) {
            Totals path = one_path_cpu(c, rng);
            local.price += path.price;
            local.delta += path.delta;
            local.vega += path.vega;
            local.rho += path.rho;
            local.price_sq += path.price_sq;
            local.delta_sq += path.delta_sq;
            local.vega_sq += path.vega_sq;
            local.rho_sq += path.rho_sq;
        }
        partial[tid] = local;
    };

    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back(worker, t);
    }
    for (auto& thread : workers) {
        thread.join();
    }

    Totals total;
    for (const auto& x : partial) {
        total.price += x.price;
        total.delta += x.delta;
        total.vega += x.vega;
        total.rho += x.rho;
        total.price_sq += x.price_sq;
        total.delta_sq += x.delta_sq;
        total.vega_sq += x.vega_sq;
        total.rho_sq += x.rho_sq;
    }
    total.price /= c.paths;
    total.delta /= c.paths;
    total.vega /= c.paths;
    total.rho /= c.paths;
    total.price_sq /= c.paths;
    total.delta_sq /= c.paths;
    total.vega_sq /= c.paths;
    total.rho_sq /= c.paths;
    return total;
}

#ifdef __CUDACC__
__device__ static uint64_t gpu_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ static double uniform01(uint64_t& state) {
    state = gpu_splitmix64(state);
    const uint64_t bits = (state >> 12) | 0x3ff0000000000000ULL;
    return __longlong_as_double(bits) - 1.0;
}

__device__ static double normal_box_muller(uint64_t& state) {
    const double u1 = fmax(uniform01(state), 1e-12);
    const double u2 = uniform01(state);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

__device__ static double gpu_sigmoid(double x) {
    if (x >= 0.0) {
        const double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = exp(x);
    return e / (1.0 + e);
}

__global__ static void aad_kernel(Config c, double* sums) {
    constexpr int MAX_STEPS = 256;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = p < c.paths && c.steps <= MAX_STEPS;

    double spot[MAX_STEPS + 1];

    const double dt = c.maturity / c.steps;
    const double sqrt_dt = sqrt(dt);
    const double drift = (c.rate - 0.5 * c.sigma * c.sigma) * dt;
    const double disc = exp(-c.rate * c.maturity);
    uint64_t state = 1234ULL + static_cast<uint64_t>(p) * 0x9e3779b97f4a7c15ULL;

    double price = 0.0;
    double delta = 0.0;
    double vega = 0.0;
    double rho = 0.0;

    if (valid) {
        spot[0] = c.spot;
        for (int i = 0; i < c.steps; ++i) {
            const double inc = drift + c.sigma * sqrt_dt * normal_box_muller(state);
            spot[i + 1] = spot[i] * exp(inc);
        }

        bool active = false;
        int active_index = -1;
        double survival = 0.0;
        double call = 0.0;

        if (c.option_type == ASIAN) {
            double average = 0.0;
            for (int i = 1; i <= c.steps; ++i) {
                average += spot[i];
            }
            average /= c.steps;
            const double intrinsic = fmax(average - c.strike, 0.0);
            price = disc * intrinsic;
            active = intrinsic > 0.0;
        } else if (c.option_type == LOOKBACK) {
            int max_index = 1;
            for (int i = 2; i <= c.steps; ++i) {
                if (spot[i] > spot[max_index]) {
                    max_index = i;
                }
            }
            const double intrinsic = fmax(spot[max_index] - c.strike, 0.0);
            price = disc * intrinsic;
            active = intrinsic > 0.0;
            active_index = max_index;
        } else if (c.option_type == BARRIER) {
            call = fmax(spot[c.steps] - c.strike, 0.0);
            survival = 1.0;
            for (int i = 1; i <= c.steps; ++i) {
                survival *= gpu_sigmoid((spot[i] - c.barrier) / c.barrier_width);
            }
            price = disc * call * survival;
            active = call > 0.0 && survival > 0.0;
        }

        rho = -c.maturity * price;
        double carry = 0.0;
        for (int i = c.steps - 1; i >= 0; --i) {
            const int j = i + 1;
            double payoff_adj = 0.0;
            if (active && c.option_type == ASIAN) {
                payoff_adj = disc / c.steps;
            } else if (active && c.option_type == LOOKBACK && j == active_index) {
                payoff_adj = disc;
            } else if (active && c.option_type == BARRIER) {
                if (j == c.steps) {
                    payoff_adj += disc * survival;
                }
                const double h = gpu_sigmoid((spot[j] - c.barrier) / c.barrier_width);
                payoff_adj += disc * call * survival * (1.0 - h) / c.barrier_width;
            }

            const double adj_next = carry + payoff_adj;
            const double exp_inc = spot[j] / spot[i];
            const double z_from_path = (log(exp_inc) - drift) / (c.sigma * sqrt_dt);
            rho += adj_next * spot[j] * dt;
            vega += adj_next * spot[j] * (-c.sigma * dt + sqrt_dt * z_from_path);
            carry = adj_next * exp_inc;
        }
        delta = carry;
    }

    extern __shared__ double shared[];
    const int tid = threadIdx.x;
    double values[8] = {
        price,
        delta,
        vega,
        rho,
        price * price,
        delta * delta,
        vega * vega,
        rho * rho,
    };

    for (int metric = 0; metric < 8; ++metric) {
        shared[metric * blockDim.x + tid] = values[metric];
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int metric = 0; metric < 8; ++metric) {
                shared[metric * blockDim.x + tid] += shared[metric * blockDim.x + tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int metric = 0; metric < 8; ++metric) {
            atomicAdd(&sums[metric], shared[metric * blockDim.x]);
        }
    }
}

static Totals run_gpu(const Config& c) {
    if (c.steps > 256) {
        throw std::runtime_error("CUDA mode supports at most 256 time steps");
    }

    double* device_sums = nullptr;
    check_cuda(cudaMalloc(&device_sums, 8 * sizeof(double)), "cudaMalloc");
    check_cuda(cudaMemset(device_sums, 0, 8 * sizeof(double)), "cudaMemset");

    const int block = 128;
    const int grid = (c.paths + block - 1) / block;
    const size_t shared_bytes = 8 * block * sizeof(double);
    aad_kernel<<<grid, block, shared_bytes>>>(c, device_sums);
    check_cuda(cudaGetLastError(), "aad_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "aad_kernel execution");

    double host_sums[8] = {};
    check_cuda(cudaMemcpy(host_sums, device_sums, 8 * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy");
    check_cuda(cudaFree(device_sums), "cudaFree");

    return {
        host_sums[0] / c.paths,
        host_sums[1] / c.paths,
        host_sums[2] / c.paths,
        host_sums[3] / c.paths,
        host_sums[4] / c.paths,
        host_sums[5] / c.paths,
        host_sums[6] / c.paths,
        host_sums[7] / c.paths,
    };
}
#endif

static Config parse_args(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + arg);
            }
            return argv[++i];
        };

        if (arg == "--gpu") c.use_gpu = true;
        else if (arg == "--paths") c.paths = std::stoi(next());
        else if (arg == "--steps") c.steps = std::stoi(next());
        else if (arg == "--threads") c.threads = std::stoi(next());
        else if (arg == "--spot") c.spot = std::stod(next());
        else if (arg == "--strike") c.strike = std::stod(next());
        else if (arg == "--rate") c.rate = std::stod(next());
        else if (arg == "--sigma") c.sigma = std::stod(next());
        else if (arg == "--maturity") c.maturity = std::stod(next());
        else if (arg == "--barrier") c.barrier = std::stod(next());
        else if (arg == "--barrier-width") c.barrier_width = std::stod(next());
        else if (arg == "--option") {
            const std::string value = next();
            if (value == "asian") c.option_type = ASIAN;
            else if (value == "lookback") c.option_type = LOOKBACK;
            else if (value == "barrier") c.option_type = BARRIER;
            else throw std::runtime_error("unknown option: " + value);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    return c;
}

static double standard_error(double mean, double second_moment, int n) {
    const double variance = std::max(0.0, second_moment - mean * mean);
    return std::sqrt(variance / n);
}

static void write_csv(
    const Config& c,
    const Totals& x,
    double ms,
    const std::string& engine
) {
    std::filesystem::create_directories("results");
    std::ofstream file("results/summary.csv");
    const double seconds = ms / 1000.0;
    const double paths_per_sec = c.paths / seconds;
    const double path_steps_per_sec = (static_cast<double>(c.paths) * c.steps) / seconds;
    const int block_size = c.use_gpu ? 128 : 0;
    const int blocks = c.use_gpu ? (c.paths + block_size - 1) / block_size : 0;
    const int cuda_threads = blocks * block_size;

    file << "option,engine,paths,steps,threads,blocks,block_size,cuda_threads,"
         << "spot,strike,rate,sigma,maturity,barrier,barrier_width,"
         << "price,delta,vega,rho,price_se,delta_se,vega_se,rho_se,"
         << "elapsed_ms,paths_per_sec,path_steps_per_sec\n";
    file << option_name(c.option_type) << "," << engine << "," << c.paths << "," << c.steps << ","
         << c.threads << "," << blocks << "," << block_size << "," << cuda_threads << ","
         << c.spot << "," << c.strike << "," << c.rate << "," << c.sigma << ","
         << c.maturity << "," << c.barrier << "," << c.barrier_width << ","
         << x.price << "," << x.delta << "," << x.vega << "," << x.rho << ","
         << standard_error(x.price, x.price_sq, c.paths) << ","
         << standard_error(x.delta, x.delta_sq, c.paths) << ","
         << standard_error(x.vega, x.vega_sq, c.paths) << ","
         << standard_error(x.rho, x.rho_sq, c.paths) << ","
         << ms << "," << paths_per_sec << "," << path_steps_per_sec << "\n";
}

int main(int argc, char** argv) {
    try {
        Config c = parse_args(argc, argv);
        const auto start = std::chrono::high_resolution_clock::now();

        std::string engine = "cpu_threads";
        Totals result;
        if (c.use_gpu) {
#ifdef __CUDACC__
            engine = "cuda";
            result = run_gpu(c);
#else
            throw std::runtime_error("GPU mode requires nvcc/CUDA build");
#endif
        } else {
            result = run_cpu(c);
        }

        const auto stop = std::chrono::high_resolution_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(stop - start).count();
        const double seconds = ms / 1000.0;
        write_csv(c, result, ms, engine);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Option: " << option_name(c.option_type) << "\n";
        std::cout << "Engine: " << engine << "\n";
        std::cout << "Price: " << result.price
                  << " +/- " << 1.96 * standard_error(result.price, result.price_sq, c.paths) << "\n";
        std::cout << "Delta: " << result.delta << "\n";
        std::cout << "Vega:  " << result.vega << "\n";
        std::cout << "Rho:   " << result.rho << "\n";
        std::cout << "Paths/sec: " << c.paths / seconds << "\n";
        std::cout << "Path-steps/sec: " << (static_cast<double>(c.paths) * c.steps) / seconds << "\n";
        std::cout << "Vanilla BS call sanity price: " << bs_call_price(c) << "\n";
        std::cout << "Elapsed ms: " << ms << "\n";
        std::cout << "Wrote results/summary.csv\n";
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
