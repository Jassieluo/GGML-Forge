#include "providers/gpt_sovits/models/t2s/sampling.h"
#include <iostream>
#include <stdexcept>

void require(bool value) { if (!value) throw std::runtime_error("sampling differs from original logits_to_probs"); }
int main() {
    try {
        // Golden values from the original PyTorch logits_to_probs, not a
        // second copy of the native selection algorithm.
        auto p = gpt_sovits::t2s_sampling_probabilities({1.1f,1.f,.9f,.8f,.7f}, {}, .5f, 2, .5f, 1);
        require(std::abs(p[0]-.549834) < 1e-5 && std::abs(p[1]-.450166) < 1e-5 && p[2]==0 && p[3]==0 && p[4]==0);
        p = gpt_sovits::t2s_sampling_probabilities({1.1f,1.f,.9f,.8f,.7f}, {}, .5f, 0, .75f, 1);
        require(std::abs(p[0]-.4017596)<1e-5 && std::abs(p[1]-.3289329)<1e-5 && std::abs(p[2]-.2693075)<1e-5 && p[3]==0);
        p = gpt_sovits::t2s_sampling_probabilities({2.f,1.f,0.f,-1.f,-2.f}, {0,0}, .5f, 1, .8f, 2);
        require(std::abs(p[0]-.5)<1e-6 && std::abs(p[1]-.5)<1e-6 && p[2]==0);
        p = gpt_sovits::t2s_sampling_probabilities({2.f,1.f,0.f}, {}, 1, 0, .01f, 1);
        require(p[0]==1 && p[1]==0 && p[2]==0);

        // Verify repetition penalty reduces a seen token's logit below EOS so argmax hits EOS.
        std::vector<float> eos_logits = {1.2f, 0.5f, 1.0f}; // index 2 is EOS
        gpt_sovits::apply_t2s_repetition_penalty(eos_logits, {0}, 1.35f);
        const auto greedy = static_cast<size_t>(std::distance(
            eos_logits.begin(), std::max_element(eos_logits.begin(), eos_logits.end())));
        require(greedy == 2);
        std::cout << "Original T2S sampling golden distributions passed\n";
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
