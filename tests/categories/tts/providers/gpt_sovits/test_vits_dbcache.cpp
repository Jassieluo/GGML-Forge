#include "providers/gpt_sovits/models/vits/vits.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #cond << std::endl; \
            return 1; \
        } \
    } while (0)

int main() {
    // 1. V5 version recognition & ModelProfile checks
    CHECK(gpt_sovits::canonical_model_version("v5dev") == "v5dev");
    CHECK(gpt_sovits::canonical_model_version("v5turbo") == "v5turbo");
    CHECK(gpt_sovits::coarse_version_from_string("v5dev") == 5);
    CHECK(gpt_sovits::coarse_version_from_string("v5turbo") == 5);

    std::unique_ptr<gpt_sovits::VITSModel> v4 = gpt_sovits::VITSModel::create_for_version("v4");
    std::unique_ptr<gpt_sovits::VITSModel> v5dev = gpt_sovits::VITSModel::create_for_version("v5dev");
    std::unique_ptr<gpt_sovits::VITSModel> v5turbo = gpt_sovits::VITSModel::create_for_version("v5turbo");
    CHECK(v4 != nullptr && v5dev != nullptr && v5turbo != nullptr);

    CHECK(v4->profile.uses_cfm && v4->profile.uses_step_embedding);
    CHECK(v5dev->profile.uses_cfm && !v5dev->profile.uses_step_embedding && v5dev->profile.is_v5());
    CHECK(std::fabs(v5dev->profile.default_cfg_rate - 1.30f) < 1e-5f);
    CHECK(std::fabs(v5dev->profile.noise_temperature - 0.875f) < 1e-5f);

    CHECK(v5turbo->profile.uses_cfm && !v5turbo->profile.uses_step_embedding && v5turbo->profile.is_v5());
    CHECK(std::fabs(v5turbo->profile.default_cfg_rate - 0.0f) < 1e-5f);
    CHECK(std::fabs(v5turbo->profile.noise_temperature - 0.875f) < 1e-5f);

    // 2. Step embedding schema difference between v4 and v5dev/v5turbo
    CHECK(v4->find_parameter("estimator.delta_embedding.first.weight") != nullptr);
    CHECK(v5dev->find_parameter("estimator.delta_embedding.first.weight") == nullptr);
    CHECK(v5turbo->find_parameter("estimator.delta_embedding.first.weight") == nullptr);
    CHECK(v5dev->find_parameter("estimator.time_embedding.first.weight") != nullptr);
    CHECK(v5turbo->find_parameter("estimator.time_embedding.first.weight") != nullptr);

    // 3. DBCacheConfig::resolve_fn modes & <16 steps safety guard
    {
        gpt_sovits::DBCacheConfig cfg;
        cfg.mode = "off";
        CHECK(cfg.resolve_fn(22, 32) == 0);

        cfg.mode = "auto";
        CHECK(cfg.resolve_fn(22, 32) == 8);
        CHECK(cfg.resolve_fn(22, 16) == 8);
        CHECK(cfg.resolve_fn(22, 8) == 0);
        CHECK(cfg.resolve_fn(22, 4) == 0);

        cfg.mode = "f4";
        CHECK(cfg.resolve_fn(22, 32) == 4);
        CHECK(cfg.resolve_fn(22, 4) == 0);
        cfg.force = true;
        CHECK(cfg.resolve_fn(22, 4) == 4);

        cfg.force = false;
        cfg.mode = "f16";
        CHECK(cfg.resolve_fn(22, 32) == 16);
        cfg.fn_override = 25; // clamped to depth - 1
        CHECK(cfg.resolve_fn(22, 32) == 21);
    }

    // 4. DBCacheBranchState::can_cache (warmup, threshold, max_cached, max_cont, max_accum)
    {
        gpt_sovits::DBCacheConfig cfg;
        cfg.mode = "f8";
        cfg.threshold = 0.02f;
        cfg.warmup = 4;
        cfg.warmup_interval = 1;
        cfg.max_cached = 3;
        cfg.max_cont = 2;
        cfg.max_accum = 0.05f;

        gpt_sovits::DBCacheBranchState br;
        // Step 0: invalid -> miss
        CHECK(!br.can_cache(0, -1.0f, cfg));
        br.record_miss();
        // Steps 1..3: warmup -> miss
        CHECK(!br.can_cache(1, 0.005f, cfg));
        br.record_miss();
        CHECK(!br.can_cache(2, 0.005f, cfg));
        br.record_miss();
        CHECK(!br.can_cache(3, 0.005f, cfg));
        br.record_miss();
        // Steps 4, 5: below threshold -> consecutive hits (cont=1,2), acc=0.01+0.01=0.02
        CHECK(br.can_cache(4, 0.01f, cfg));
        CHECK(br.can_cache(5, 0.01f, cfg));
        // Step 6: max_cont == 2 triggers -> forced miss + cont reset to 0 (acc=0.03)
        CHECK(!br.can_cache(6, 0.01f, cfg));
        br.record_miss();
        // Step 7: max_cached == 3 allows 3rd hit (acc=0.04)
        CHECK(br.can_cache(7, 0.01f, cfg));
        // Step 8: max_cached == 3 exhausted -> miss
        CHECK(!br.can_cache(8, 0.005f, cfg));
    }

    std::cout << "All V5 + DBCache unit tests passed.\n";
    return 0;
}
