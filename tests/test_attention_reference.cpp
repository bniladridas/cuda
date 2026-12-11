#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <vector>

#include "attention_reference.h"
#include "host_utils.h"

int main() {
  const auto output =
      host::attention_reference({1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f},
                                {2.0f, 4.0f, 6.0f, 8.0f}, 2, 2, 2, 2);
  host::check(output.size() == 4, "attention_reference", "output shape");
  for (float value : output) {
    host::check(std::isfinite(value), "attention_reference", "non-finite output");
  }
  const auto empty = host::attention_reference({}, {}, {}, 0, 2, 2, 2);
  host::check(empty.empty(), "attention_reference", "zero query length");
  const auto stable =
      host::attention_reference({1000.0f, 1000.0f}, {1000.0f, 999.0f, -1000.0f, -999.0f},
                                {1.0f, 2.0f, 3.0f, 4.0f}, 1, 2, 2, 2);
  host::check(stable.size() == 2 && std::isfinite(stable[0]) && std::isfinite(stable[1]),
              "attention_reference", "stable large logits");

  const std::size_t max = std::numeric_limits<std::size_t>::max();
  host::check(host::attention_reference({}, {}, {}, max, 1, 2, 1).empty(),
              "attention_reference", "query shape multiplication overflow");
  host::check(host::attention_reference({}, {}, {}, 1, max, 2, 1).empty(),
              "attention_reference", "key shape multiplication overflow");
  host::check(host::attention_reference({}, {}, {}, 1, max, 1, 2).empty(),
              "attention_reference", "value shape multiplication overflow");
  host::check(host::attention_reference({}, {}, {}, max, 2, 1, 1).empty(),
              "attention_reference", "score shape multiplication overflow");
  host::check(host::attention_reference({}, {}, {}, max, 1, 1, 2).empty(),
              "attention_reference",
              "output shape multiplication overflow");

  std::vector<double> scores = {1.0};
  std::vector<double> probabilities = {1.0};
  host::attention_reference_intermediates({}, {}, 2, 1, max, &scores, &probabilities);
  host::check(scores.empty() && probabilities.empty(), "attention_reference",
              "intermediate query shape multiplication overflow");
  scores = {1.0};
  probabilities = {1.0};
  host::attention_reference_intermediates({}, {}, 1, 2, max, &scores, &probabilities);
  host::check(scores.empty() && probabilities.empty(), "attention_reference",
              "intermediate key shape multiplication overflow");
  scores = {1.0};
  probabilities = {1.0};
  host::attention_reference_intermediates({}, {}, 1, 1, 1, &scores, &probabilities);
  host::check(scores.empty() && probabilities.empty(), "attention_reference",
              "intermediate input size mismatch");

  std::printf("OK [attention_reference] all host checks passed\n");
  return 0;
}
