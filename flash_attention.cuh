#pragma once

#include <iosfwd>
#include <vector>

bool flash_attention_forward_cuda(const std::vector<float> &q,
                                  const std::vector<float> &k,
                                  const std::vector<float> &v,
                                  int seq_len, int dim, int numheads,
                                  std::vector<float> &output,
                                  std::vector<float> &log_sum_exp);

bool flash_attention_backward_cuda(const std::vector<float> &q,
                                   const std::vector<float> &k,
                                   const std::vector<float> &v,
                                   const std::vector<float> &output,
                                   const std::vector<float> &log_sum_exp,
                                   const std::vector<float> &d_output,
                                   int seq_len, int dim, int numheads,
                                   std::vector<float> &d_q,
                                   std::vector<float> &d_k,
                                   std::vector<float> &d_v);

bool flash_attention_self_test();
bool flash_attention_benchmark(std::ostream &output);
