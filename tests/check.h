// Minimal test harness: no dependencies, prints every measured value next to its limit.
#pragma once
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace aetest {

struct State {
    int checks = 0, failures = 0;
    std::string current;
};
inline State& state() { static State s; return s; }

inline bool check(bool ok, const char* expr, const char* file, int line) {
    ++state().checks;
    if (!ok) {
        ++state().failures;
        std::printf("    FAIL %s:%d  %s\n", file, line, expr);
    }
    return ok;
}
inline bool checkLimit(const char* what, double value, const char* op, double limit, bool ok) {
    ++state().checks;
    if (!ok) ++state().failures;
    std::printf("    %s %-46s %12.5g  %s %.5g\n", ok ? "ok  " : "FAIL", what, value, op, limit);
    return ok;
}

struct Case { const char* name; std::function<void()> fn; };
inline std::vector<Case>& cases() { static std::vector<Case> c; return c; }
struct Registrar { Registrar(const char* n, std::function<void()> f) { cases().push_back({n, std::move(f)}); } };

inline int runAll(const char* filter) {
    int ran = 0;
    for (const Case& c : cases()) {
        if (filter && std::string(c.name).find(filter) == std::string::npos) continue;
        int before = state().failures;
        std::printf("[ RUN  ] %s\n", c.name);
        std::fflush(stdout);
        c.fn();
        std::printf("[ %s ] %s\n", state().failures == before ? " OK " : "FAIL", c.name);
        std::fflush(stdout);
        ++ran;
    }
    std::printf("\n%d cases, %d checks, %d failures\n", ran, state().checks, state().failures);
    return state().failures || !ran ? 1 : 0;
}

}  // namespace aetest

#define AE_CONCAT2(a, b) a##b
#define AE_CONCAT(a, b) AE_CONCAT2(a, b)
#define TEST(name)                                                                  \
    static void AE_CONCAT(test_, __LINE__)();                                       \
    static aetest::Registrar AE_CONCAT(reg_, __LINE__)(name, AE_CONCAT(test_, __LINE__)); \
    static void AE_CONCAT(test_, __LINE__)()
#define CHECK(e) aetest::check((e), #e, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, eps) aetest::check(std::fabs((a) - (b)) <= (eps), #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_LT(what, v, limit) aetest::checkLimit(what, (v), "<", (limit), (v) < (limit))
#define CHECK_GT(what, v, limit) aetest::checkLimit(what, (v), ">", (limit), (v) > (limit))
