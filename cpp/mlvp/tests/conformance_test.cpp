#include "mlvp/core.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using mlvp::Dag;
using mlvp::Executor;
using mlvp::ExecutorRanking;
using mlvp::MlvpConfig;
using mlvp::MlvpPolicy;
using mlvp::NodeType;
using mlvp::OnlineSimulator;
using mlvp::Platform;
using Rankings = std::vector<ExecutorRanking>;

void AddTimedTask(Dag* dag, int id, double seconds_at_one_gflops, NodeType type) {
  dag->AddTask(id, seconds_at_one_gflops * 1e9, 0.0, type);
}

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void RequireNear(double actual, double expected, const std::string& message) {
  const double tolerance = 1e-12 * std::max(1.0, std::fabs(expected));
  if (!std::isfinite(actual) || std::fabs(actual - expected) > tolerance) {
    std::ostringstream error;
    error.precision(17);
    error << message << ": expected " << expected << ", got " << actual;
    throw std::runtime_error(error.str());
  }
}

// Aborting at a policy callback observes a real Run state without exposing or
// duplicating the simulator's internal event, assignment or voting routines.
struct ObservationComplete {};

class CapturePolicy final : public mlvp::SchedulingPolicy {
 public:
  using Callback = std::function<Rankings(const OnlineSimulator&, std::size_t)>;

  explicit CapturePolicy(Callback callback) : callback_(std::move(callback)) {}

  std::string name() const override { return "conformance-capture"; }

  Rankings Rank(const OnlineSimulator& simulator) const override {
    return callback_(simulator, calls_++);
  }

 private:
  Callback callback_;
  mutable std::size_t calls_ = 0;
};

void ObserveRun(OnlineSimulator& simulator, CapturePolicy::Callback callback) {
  const CapturePolicy capture(std::move(callback));
  try {
    simulator.Run(capture);
  } catch (const ObservationComplete&) {
    return;
  }
  throw std::runtime_error("simulation completed before the requested observation");
}

Rankings EmptyRankings(const OnlineSimulator& simulator) {
  return Rankings(simulator.platform().size());
}

void Assign(Rankings* rankings, const OnlineSimulator& simulator,
            std::size_t executor, int task_id) {
  rankings->at(executor).push_back({simulator.dag().IndexFromId(task_id), 1.0});
}

bool ReadyContains(const OnlineSimulator& simulator, int task_id) {
  const std::size_t index = simulator.dag().IndexFromId(task_id);
  const auto& ready = simulator.ready_tasks();
  return std::find(ready.begin(), ready.end(), index) != ready.end();
}

double ScoreFor(const Rankings& rankings, const OnlineSimulator& simulator,
                std::size_t executor, int task_id) {
  const std::size_t index = simulator.dag().IndexFromId(task_id);
  for (const auto& ranked : rankings.at(executor)) {
    if (ranked.task_index == index) {
      return ranked.score;
    }
  }
  throw std::runtime_error("expected candidate is absent from ranking");
}

MlvpConfig UniformConfig() {
  MlvpConfig config;
  config.random_recipients = false;
  config.weights = {0.0, 0.0, 0.0};
  config.max_iterations = 0;
  return config;
}

void CheckCandidateSet(const OnlineSimulator& simulator,
                       const ExecutorRanking& ranking, std::size_t executor,
                       std::size_t expected_count) {
  Require(ranking.size() == expected_count,
          "candidate quota: expected " + std::to_string(expected_count) +
              ", got " + std::to_string(ranking.size()));
  std::set<std::size_t> distinct;
  double total = 0.0;
  for (const auto& candidate : ranking) {
    Require(distinct.insert(candidate.task_index).second, "candidate sampled twice");
    Require(simulator.dag().task(candidate.task_index).type ==
                simulator.platform().executor(executor).type,
            "candidate has an incompatible task type");
    Require(std::find(simulator.ready_tasks().begin(), simulator.ready_tasks().end(),
                      candidate.task_index) != simulator.ready_tasks().end(),
            "sample contains a task outside the ready set");
    Require(candidate.score >= 0.0, "negative candidate preference");
    total += candidate.score;
  }
  RequireNear(total, expected_count == 0 ? 0.0 : 1.0, "preference normalization");
}

void SamplingNarrow() {
  Dag dag;
  for (int id = 1; id <= 3; ++id) {
    AddTimedTask(&dag, id, 1.0, NodeType::kCpu);
  }
  OnlineSimulator simulator(dag, Platform({
      Executor{0, NodeType::kCpu, 1.0},
      Executor{1, NodeType::kGpu, 1.0},
      Executor{2, NodeType::kIo, 1.0},
  }));
  const MlvpPolicy policy(UniformConfig());
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
    Require(call == 0, "unexpected sampling callback");
    const Rankings rankings = policy.Rank(state);
    Require(rankings.size() == 3, "one ranking per executor required");
    // Three globally ready tasks and three total executors give ceil(1.25)=2,
    // even though only the CPU executor has compatible candidates.
    CheckCandidateSet(state, rankings[0], 0, 2);
    CheckCandidateSet(state, rankings[1], 1, 0);
    CheckCandidateSet(state, rankings[2], 2, 0);
    throw ObservationComplete{};
  });
}

void SamplingWide() {
  Dag dag;
  std::vector<Executor> executors;
  const std::vector<NodeType> types{NodeType::kCpu, NodeType::kGpu, NodeType::kIo};
  for (std::size_t type = 0; type < types.size(); ++type) {
    for (int task = 0; task < 80; ++task) {
      AddTimedTask(&dag, static_cast<int>(type) * 100 + task, 1.0, types[type]);
    }
    for (int executor = 0; executor < 8; ++executor) {
      executors.push_back({static_cast<int>(executors.size()), types[type], 1.0});
    }
  }
  OnlineSimulator simulator(dag, Platform(executors));
  const MlvpPolicy first(UniformConfig());
  const MlvpPolicy second(UniformConfig());
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
    Require(call == 0, "unexpected sampling callback");
    const Rankings rankings = first.Rank(state);
    const Rankings repeated = second.Rank(state);
    Require(rankings.size() == 24, "one ranking per executor required");
    // ceil(240/(0.8*24))=13; this detects retaining the former fixed count eight.
    for (std::size_t executor = 0; executor < rankings.size(); ++executor) {
      CheckCandidateSet(state, rankings[executor], executor, 13);
      Require(repeated[executor].size() == rankings[executor].size(),
              "same seed changed sample size");
      for (std::size_t i = 0; i < rankings[executor].size(); ++i) {
        Require(rankings[executor][i].task_index == repeated[executor][i].task_index,
                "same seed changed candidate sampling");
        RequireNear(rankings[executor][i].score, repeated[executor][i].score,
                    "same seed changed preference");
      }
    }
    throw ObservationComplete{};
  });
}

void SamplingTotalExecutors() {
  Dag dag;
  std::vector<Executor> executors;
  for (int executor = 0; executor < 12; ++executor) {
    executors.push_back({executor, NodeType::kCpu, 1.0});
  }
  for (int id = 100; id < 111; ++id) {
    AddTimedTask(&dag, id, 100.0, NodeType::kCpu);
  }
  AddTimedTask(&dag, 111, 1.0, NodeType::kCpu);
  for (int id = 200; id < 203; ++id) {
    AddTimedTask(&dag, id, 1.0, NodeType::kCpu);
  }
  OnlineSimulator simulator(dag, Platform(executors));
  const MlvpPolicy policy(UniformConfig());
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
    if (call == 0) {
      Rankings seed = EmptyRankings(state);
      for (std::size_t executor = 0; executor < 12; ++executor) {
        Assign(&seed, state, executor, 100 + static_cast<int>(executor));
      }
      return seed;
    }
    Require(call == 1, "unexpected sampling callback");
    RequireNear(state.current_time(), 1.0, "observation time");
    Require(state.ready_tasks().size() == 3, "expected three unassigned ready tasks");
    const Rankings rankings = policy.Rank(state);
    for (std::size_t executor = 0; executor < 11; ++executor) {
      Require(!state.executor_idle(executor), "seed executor should remain busy");
      CheckCandidateSet(state, rankings[executor], executor, 0);
    }
    // The denominator remains all twelve executors, rather than the single idle
    // executor: ceil(3/(0.8*12))=1.
    CheckCandidateSet(state, rankings[11], 11, 1);
    throw ObservationComplete{};
  });
}

void EmptyDag() {
  OnlineSimulator simulator(Dag{}, Platform({Executor{0, NodeType::kCpu, 1.0}}));
  const CapturePolicy capture([](const OnlineSimulator&, std::size_t) -> Rankings {
    throw std::runtime_error("empty DAG must not request a ranking");
  });
  const auto result = simulator.Run(capture);
  Require(result.completed_tasks == 0 && result.cycles == 0, "empty DAG did work");
  RequireNear(result.makespan, 0.0, "empty DAG makespan");
}

Dag StoppingDag() {
  Dag dag;
  for (int id = 1; id <= 4; ++id) {
    AddTimedTask(&dag, id, 1.0, NodeType::kCpu);
  }
  dag.AddEdge(1, 3, 0.0);
  dag.AddEdge(2, 3, 0.0);
  dag.AddEdge(2, 4, 0.0);
  return dag;
}

void StoppingInitial() {
  OnlineSimulator simulator(StoppingDag(), Platform({
      Executor{0, NodeType::kCpu, 1.0}, Executor{1, NodeType::kCpu, 1.0},
  }));
  MlvpConfig config;
  config.random_recipients = false;
  config.weights = {1.0, 0.0, 0.0};
  config.max_iterations = 1;
  const MlvpPolicy policy(config);
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
    Require(call == 0, "unexpected stopping callback");
    const Rankings rankings = policy.Rank(state);
    // W(A)=2 and W(B)=3/2 yield (4/7,3/7). Identical initial scalar loads
    // satisfy the stopping test before a collision update could change them.
    for (std::size_t executor = 0; executor < 2; ++executor) {
      RequireNear(ScoreFor(rankings, state, executor, 1), 4.0 / 7.0,
                  "initial agreement must preserve A preference");
      RequireNear(ScoreFor(rankings, state, executor, 2), 3.0 / 7.0,
                  "initial agreement must preserve B preference");
    }
    throw ObservationComplete{};
  });
}

void StoppingAfterRound() {
  OnlineSimulator simulator(StoppingDag(), Platform({
      Executor{0, NodeType::kCpu, 1.0}, Executor{1, NodeType::kCpu, 2.0},
  }));
  MlvpConfig config;
  config.random_recipients = false;
  config.weights = {1.0, 0.0, 0.0};
  config.gamma = 0.5;
  config.load_balance_gain = 0.0;
  config.max_iterations = 8;
  const MlvpPolicy policy(config);
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
    Require(call == 0, "unexpected stopping callback");
    const Rankings rankings = policy.Rank(state);
    // One round equalizes scalar loads (1,1/2) at 3/4 and gives (7/13,6/13).
    // A second preference update would incorrectly give (13/25,12/25).
    for (std::size_t executor = 0; executor < 2; ++executor) {
      RequireNear(ScoreFor(rankings, state, executor, 1), 7.0 / 13.0,
                  "agreement after one round must preserve A preference");
      RequireNear(ScoreFor(rankings, state, executor, 2), 6.0 / 13.0,
                  "agreement after one round must preserve B preference");
    }
    throw ObservationComplete{};
  });
}

void BusyProjection() {
  Dag dag;
  AddTimedTask(&dag, 1, 101.0, NodeType::kCpu);
  AddTimedTask(&dag, 2, 1.0, NodeType::kGpu);
  AddTimedTask(&dag, 3, 1.0, NodeType::kCpu);
  AddTimedTask(&dag, 4, 3.0, NodeType::kCpu);
  dag.AddEdge(2, 3, 0.0);
  dag.AddEdge(2, 4, 0.0);
  for (int i = 0; i < 11; ++i) {
    AddTimedTask(&dag, 100 + i, 2.0, NodeType::kGpu);
    AddTimedTask(&dag, 200 + i, 2.0, NodeType::kIo);
    dag.AddEdge(2, 100 + i, 0.0);
    dag.AddEdge(2, 200 + i, 0.0);
  }
  std::vector<Executor> executors;
  for (int i = 0; i < 12; ++i) {
    const NodeType type = i < 4 ? NodeType::kCpu : (i < 8 ? NodeType::kGpu : NodeType::kIo);
    executors.push_back({i, type, 1.0});
  }
  OnlineSimulator simulator(dag, Platform(executors));
  MlvpConfig config = UniformConfig();
  config.collision_penalty = 0.0;
  config.load_balance_gain = 0.5;
  config.gamma = 0.2;
  config.max_iterations = 2;
  config.epsilon = 0.0;
  const MlvpPolicy policy(config);
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
    if (call == 0) {
      Rankings seed = EmptyRankings(state);
      Assign(&seed, state, 0, 1);
      Assign(&seed, state, 4, 2);
      return seed;
    }
    Require(call == 1, "unexpected projection callback");
    RequireNear(state.current_time(), 1.0, "projection observation time");
    RequireNear(state.remaining_load(0), 100.0, "busy seed remaining load");
    Require(state.ready_tasks().size() == 24, "projection ready width");
    const Rankings rankings = policy.Rank(state);
    Require(rankings[0].empty(), "busy executor must not receive candidates");
    // Exact two-round oracle: the first raw busy update is -115.6, so the
    // common nonnegative projection gives 0. The next CPU imbalance is
    // 1477/5013, yielding the fractions below. Leaving the busy state negative
    // instead produces (1/2,1/2). Equal-cost GPU/IO candidates remove seed
    // dependence, while both CPU candidates fit within the quota three.
    for (std::size_t executor = 1; executor < 4; ++executor) {
      Require(rankings[executor].size() == 2, "CPU candidates must both be present");
      RequireNear(ScoreFor(rankings, state, executor, 3), 25647.0 / 37150.0,
                  "busy projection must affect the second-round short preference");
      RequireNear(ScoreFor(rankings, state, executor, 4), 11503.0 / 37150.0,
                  "busy projection must affect the second-round long preference");
    }
    throw ObservationComplete{};
  });
}

void MetadataUpdatesReset() {
  Dag dag;
  for (int id = 1; id <= 7; ++id) {
    AddTimedTask(&dag, id, 1.0, NodeType::kCpu);
  }
  dag.AddEdge(1, 7, 0.0);
  dag.AddEdge(2, 7, 0.0);
  dag.AddEdge(3, 7, 0.0);
  dag.AddEdge(4, 5, 0.0);
  dag.AddEdge(5, 6, 0.0);
  dag.AddEdge(6, 7, 0.0);
  OnlineSimulator simulator(dag, Platform({
      Executor{0, NodeType::kCpu, 1.0}, Executor{1, NodeType::kCpu, 1.0},
      Executor{2, NodeType::kCpu, 1.0},
  }));
  // Reusing this same simulator verifies initialization as well as batched
  // same-time completion updates in an incremental predecessor counter.
  for (int run = 0; run < 2; ++run) {
    ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
      const std::size_t target = state.dag().IndexFromId(7);
      if (call == 0) {
        Require(state.UnfinishedPredecessorCount(target) == 4,
                "unfinished metadata must include the hidden fourth parent");
        Require(state.VisiblePredecessorCount(target) == 3,
                "visible parent count must exclude the hidden parent");
        Rankings seed = EmptyRankings(state);
        Assign(&seed, state, 0, 1);
        Assign(&seed, state, 1, 2);
        return seed;
      }
      Require(call == 1, "unexpected metadata callback");
      RequireNear(state.current_time(), 1.0, "metadata observation time");
      Require(state.UnfinishedPredecessorCount(target) == 2,
              "same-time completions must each decrement unfinished metadata");
      Require(state.VisiblePredecessorCount(target) == 1,
              "visible predecessor metadata must update with the window");
      throw ObservationComplete{};
    });
  }
  const auto result = simulator.Run(mlvp::FifoPolicy{});
  Require(result.completed_tasks == dag.size(), "metadata fixture must finish normally");
  Require(simulator.UnfinishedPredecessorCount(dag.IndexFromId(7)) == 0,
          "completed target must have no unfinished predecessors");
}

void DataReadinessReservation() {
  Dag dag;
  AddTimedTask(&dag, 1, 1.0, NodeType::kCpu);
  AddTimedTask(&dag, 2, 2.0, NodeType::kCpu);
  AddTimedTask(&dag, 3, 1.0, NodeType::kGpu);
  AddTimedTask(&dag, 4, 1.0, NodeType::kCpu);
  dag.AddEdge(1, 3, 2.0 * mlvp::kBandwidthBytesPerSecond);
  OnlineSimulator simulator(dag, Platform({
      Executor{0, NodeType::kCpu, 1.0}, Executor{1, NodeType::kGpu, 1.0},
      Executor{2, NodeType::kCpu, 1.0},
  }));
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
    if (call == 0) {
      Rankings seed = EmptyRankings(state);
      Assign(&seed, state, 0, 1);
      Assign(&seed, state, 2, 2);
      return seed;
    }
    if (call == 1) {
      RequireNear(state.current_time(), 1.0, "parent completion time");
      Require(ReadyContains(state, 3), "completed parent must release successor for assignment");
      Require(state.executor_idle(1), "destination must initially be idle");
      const std::size_t successor = state.dag().IndexFromId(3);
      RequireNear(state.task_ready_time(successor), 1.0, "precedence eligibility time");
      RequireNear(state.EstimatedStart(successor, 1), 3.0, "destination data-ready start");
      RequireNear(state.EstimatedFinish(successor, 1), 4.0, "communication-aware finish");
      Rankings assignment = EmptyRankings(state);
      Assign(&assignment, state, 1, 3);
      return assignment;
    }
    Require(call == 2, "unexpected data-readiness callback");
    RequireNear(state.current_time(), 2.0, "intermediate completion time");
    Require(!state.executor_idle(1), "assigned destination must be reserved while awaiting data");
    RequireNear(state.remaining_load(1), 2.0, "reservation includes remaining input wait and execution");
    Require(!ReadyContains(state, 3), "assigned successor must leave the ready set");
    Require(ReadyContains(state, 4), "unassigned ready task must remain available");
    throw ObservationComplete{};
  });
}

// A completed GPU parent releases two CPU tasks. The shorter task's remote
// input wait makes its EFT larger: ranking must still follow processing/weight.
void BaselineCommunication(bool maxmin) {
  Dag dag;
  AddTimedTask(&dag, 1, 1.0, NodeType::kGpu);
  AddTimedTask(&dag, 2, 1.0, NodeType::kCpu);
  AddTimedTask(&dag, 3, 2.0, NodeType::kCpu);
  dag.AddEdge(1, 2, 4.0 * mlvp::kBandwidthBytesPerSecond);
  dag.AddEdge(1, 3, 0.0);
  OnlineSimulator simulator(dag, Platform({
      Executor{9, NodeType::kGpu, 1.0}, Executor{8, NodeType::kCpu, 1.0},
      Executor{7, NodeType::kCpu, 2.0},
  }));
  const auto policy = mlvp::MakePolicy(maxmin ? "maxmin" : "minmin", MlvpConfig{});
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t call) -> Rankings {
    if (call == 0) {
      Rankings seed = EmptyRankings(state);
      Assign(&seed, state, 0, 1);
      return seed;
    }
    Require(call == 1, "unexpected baseline callback");
    RequireNear(state.current_time(), 1.0, "baseline parent completion");
    Require(ReadyContains(state, 2) && ReadyContains(state, 3),
            "both predecessor-complete candidates must be eligible");
    const Rankings rankings = policy->Rank(state);
    Require(rankings[0].empty(), "incompatible executor received CPU candidates");
    for (std::size_t executor = 1; executor < 3; ++executor) {
      const std::size_t short_task = state.dag().IndexFromId(2);
      const std::size_t long_task = state.dag().IndexFromId(3);
      Require(state.EstimatedFinish(short_task, executor) >
                  state.EstimatedFinish(long_task, executor), "EFT must reverse compute order");
      Require(rankings[executor].size() == 2, "both compatible tasks must be ranked");
      Require(rankings[executor][0].task_index == (maxmin ? long_task : short_task),
              maxmin ? "MaxMin must choose largest weight despite smaller EFT"
                     : "MinMin must choose shortest processing despite larger EFT");
      for (int id : {2, 3}) {
        const std::size_t task = state.dag().IndexFromId(id);
        RequireNear(ScoreFor(rankings, state, executor, id),
                    maxmin ? state.dag().task(task).compute_cost
                           : -state.ProcessingTime(task, executor), "paper-led baseline score");
      }
    }
    throw ObservationComplete{};
  });
}

void BaselineMinMinCommunication() { BaselineCommunication(false); }
void BaselineMaxMinCommunication() { BaselineCommunication(true); }

void BaselineExactTaskTies() {
  Dag dag;
  AddTimedTask(&dag, 90, 1.0, NodeType::kCpu);
  AddTimedTask(&dag, 10, 1.0, NodeType::kCpu);
  OnlineSimulator simulator(dag, Platform({Executor{9, NodeType::kCpu, 1.0}}));
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t) -> Rankings {
    for (const char* name : {"minmin", "maxmin"}) {
      const Rankings rankings = mlvp::MakePolicy(name, MlvpConfig{})->Rank(state);
      Require(rankings[0].size() == 2 && rankings[0][0].task_index == 0 &&
                  rankings[0][1].task_index == 1, "exact ties must use stored task index");
    }
    throw ObservationComplete{};
  });
}

int ClaimWinner(double first_score, double second_score) {
  Dag dag;
  AddTimedTask(&dag, 7, 1.0, NodeType::kCpu);
  AddTimedTask(&dag, 8, 1.0, NodeType::kCpu);
  OnlineSimulator simulator(dag, Platform({
      Executor{99, NodeType::kCpu, 1.0}, Executor{11, NodeType::kCpu, 1.0},
  }));
  const CapturePolicy policy([&](const OnlineSimulator& state, std::size_t) {
    Rankings rankings = EmptyRankings(state);
    rankings[0] = {{state.dag().IndexFromId(7), first_score},
                   {state.dag().IndexFromId(8), 0.0}};
    rankings[1] = {{state.dag().IndexFromId(7), second_score},
                   {state.dag().IndexFromId(8), 0.0}};
    return rankings;
  });
  const auto result = simulator.Run(policy);
  Require(result.completed_tasks == 2, "claim loser must receive fallback task");
  return result.task_executor_ids.at(dag.IndexFromId(7));
}

void BaselineExactClaimTie() {
  Require(ClaimWinner(1.0, 1.0) == 99, "exact claim tie must use stored executor index");
}

void BaselineNearEqualClaimMax() {
  Require(ClaimWinner(1.0, 1.0 + 0.75e-9) == 11,
          "a strictly higher score must win even within the former epsilon");
}

void BaselineNearEqualScoreOrder() {
  Dag dag;
  for (int i = 0; i < 3; ++i) {
    dag.AddTask(30 - i, 1.0 + static_cast<double>(i) * 0.75e-9, 0.0, NodeType::kCpu);
  }
  OnlineSimulator simulator(dag, Platform({Executor{9, NodeType::kCpu, 1.0}}));
  ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t) -> Rankings {
    const Rankings rankings = mlvp::LocalMaxMinPolicy{}.Rank(state);
    Require(rankings[0].size() == 3, "three near-equal candidates required");
    for (std::size_t i = 0; i < 3; ++i) {
      Require(rankings[0][i].task_index == 2 - i, "near-equal scores must have exact descending order");
      if (i > 0) Require(rankings[0][i - 1].score > rankings[0][i].score,
                         "returned scores must be strictly descending");
    }
    throw ObservationComplete{};
  });
}

void NearCoincidentEventOrder() {
  constexpr double earliest = 1.0;
  constexpr double latest = 1.0 + 1.5e-9;
  Dag dag;
  AddTimedTask(&dag, 10, latest, NodeType::kCpu);
  AddTimedTask(&dag, 20, 1.0 + 0.75e-9, NodeType::kCpu);
  AddTimedTask(&dag, 30, earliest, NodeType::kCpu);
  AddTimedTask(&dag, 40, 1.0, NodeType::kCpu);
  dag.AddEdge(20, 40, 0.0);
  OnlineSimulator simulator(dag, Platform({
      Executor{0, NodeType::kCpu, 1.0}, Executor{1, NodeType::kCpu, 1.0},
      Executor{2, NodeType::kCpu, 1.0}, Executor{3, NodeType::kCpu, 1.0},
  }));
  std::vector<double> clock;
  const CapturePolicy policy([&](const OnlineSimulator& state, std::size_t call) {
    clock.push_back(state.current_time());
    Rankings rankings = EmptyRankings(state);
    if (call == 0) {
      // Commit the three near-coincident completions in chronological order,
      // opposite to their task index order.
      Assign(&rankings, state, 0, 30);
      Assign(&rankings, state, 1, 20);
      Assign(&rankings, state, 2, 10);
    } else if (call == 1) {
      Require(ReadyContains(state, 40), "middle completion releases its child");
      // Leave the successor ready so the next event batch is also observable.
    } else if (call == 2) {
      Assign(&rankings, state, 3, 40);
    } else {
      throw std::runtime_error("unexpected event batch");
    }
    return rankings;
  });
  const auto result = simulator.Run(policy);
  Require(result.completed_tasks == 4, "all tasks must finish");
  Require(clock.size() == 3, "expected two observable batches after initial dispatch");
  Require(std::is_sorted(clock.begin(), clock.end()), "simulation clock moved backward");
  RequireNear(clock[1], 1.0 + 0.75e-9, "child cannot be released at the earlier distinct event");
  RequireNear(clock[2], latest, "later distinct completion forms its own event");
}

struct TestCase {
  const char* name;
  void (*run)();
};

void RandomRecipientCountsAndOneExchange() {
  for (std::size_t count : {3, 6, 12, 24}) {
    Dag dag;
    for (int i = 0; i < 40; ++i) AddTimedTask(&dag, i, 1 + i, NodeType::kCpu);
    std::vector<Executor> executors;
    for (std::size_t i = 0; i < count; ++i) executors.push_back({static_cast<int>(i), NodeType::kCpu, 1.0});
    OnlineSimulator simulator(dag, Platform(executors));
    ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t) -> Rankings {
      MlvpConfig config; config.seed = 7; config.weights = {0, 0, 0};
      MlvpPolicy policy(config); policy.Rank(state);
      const auto& d = policy.diagnostics();
      const std::size_t expected = (count + 2) / 4;
      Require(d.exchanges == 1, "one preparation exchange");
      for (std::size_t sender = 0; sender < count; ++sender) {
        std::set<std::size_t> recipients(d.outgoing[sender].begin(), d.outgoing[sender].end());
        Require(recipients.size() == expected && !recipients.count(sender), "recipient count/self/duplicates");
        for (auto receiver : recipients)
          Require(std::find(d.incoming[receiver].begin(), d.incoming[receiver].end(), sender)
                  != d.incoming[receiver].end(), "directed incoming orientation");
      }
      throw ObservationComplete{};
    });
  }
}

void TinyPositivePreferences() {
  const auto tiny = mlvp::InitialPreferences({1e-12, 0});
  RequireNear(tiny[0], 1, "tiny positive mass");
  RequireNear(tiny[1], 0, "zero preference retained");
  const auto mixed = mlvp::InitialPreferences({-2, 0, 3});
  RequireNear(mixed[2], 1, "mixed positive parts");
  const auto uniform = mlvp::InitialPreferences({-1, 0});
  RequireNear(uniform[0], .5, "all nonpositive uniform");
  Require(mlvp::InitialPreferences({}).empty(), "empty preferences");
  mlvp::MlvpWeights weights;
  RequireNear(weights.alpha_w*2 + weights.alpha_q*3 - weights.alpha_z*.5, 420, "raw fitted weights");
}

void InitialAgreementThreshold() {
  for (double gap : {0.0, .05, .051}) {
    Dag dag; AddTimedTask(&dag, 0, 0, NodeType::kCpu); AddTimedTask(&dag, 1, gap, NodeType::kGpu);
    OnlineSimulator sim(dag, Platform({{0,NodeType::kCpu,1},{1,NodeType::kGpu,1}}));
    ObserveRun(sim, [&](const OnlineSimulator& state, std::size_t) -> Rankings {
      MlvpConfig config; config.random_recipients=false; config.weights={0,0,0};
      MlvpPolicy policy(config); policy.Rank(state);
      Require(policy.diagnostics().updates == (gap > .05 ? 1U : 0U), "initial threshold updates");
      throw ObservationComplete{};
    });
  }
}

void IndependentSenderOverlap() {
  for (bool same_sender : {false,true}) {
    Dag dag;
    AddTimedTask(&dag,0,1,NodeType::kCpu);
    AddTimedTask(&dag,1,1,NodeType::kCpu);
    AddTimedTask(&dag,2,1,NodeType::kGpu);
    AddTimedTask(&dag,3,1,NodeType::kIo);
    dag.AddEdge(0,2,mlvp::kBandwidthBytesPerSecond);
    dag.AddEdge(same_sender?0:1,3,mlvp::kBandwidthBytesPerSecond);
    Platform p({{0,NodeType::kCpu,1},{1,NodeType::kCpu,1},{2,NodeType::kGpu,1},{3,NodeType::kIo,1}});
    mlvp::FifoPolicy policy; OnlineSimulator sim(dag,p); auto result=sim.Run(policy);
    RequireNear(result.makespan,same_sender?4:3,"sender serialization and independent overlap");
  }
}

void HiddenDagInvariantAndSingleTypeRankings() {
  std::vector<Rankings> observed;
  for (int variant = 0; variant < 2; ++variant) {
    Dag dag;
    for (int id=0; id<8; ++id)
      AddTimedTask(&dag, id, id >= 4 ? (variant ? 20 : 2) : id+1,
                   id < 2 ? NodeType::kCpu : id < 4 ? NodeType::kGpu : NodeType::kIo);
    dag.AddEdge(0,2,0); dag.AddEdge(1,3,0);
    dag.AddEdge(2,4,0); dag.AddEdge(3,5,0);
    dag.AddEdge(4,6,variant ? 99 : 1); dag.AddEdge(5,7,variant ? 100 : 2);
    OnlineSimulator simulator(dag, Platform({{0,NodeType::kCpu,1},
        {1,NodeType::kGpu,1},{2,NodeType::kIo,1}}));
    MlvpConfig config; config.candidate_cap=2; config.epsilon=0; config.seed=21;
    MlvpPolicy policy(config);
    ObserveRun(simulator, [&](const OnlineSimulator& state, std::size_t)->Rankings {
      auto rankings=policy.Rank(state);
      const auto& d=policy.diagnostics();
      Require(d.updates == 1, "fixture must execute a voting update");
      for (std::size_t e=0;e<d.candidates.size();++e)
        for (std::size_t i=0;i<d.candidates[e].size();++i)
          RequireNear(ScoreFor(rankings,state,e,state.dag().task(d.candidates[e][i]).id),
                      d.initial_preferences[e][i], "one executor per type preserves preferences");
      observed.push_back(rankings);
      throw ObservationComplete{};
    });
  }
  for (std::size_t e=0;e<observed[0].size();++e) {
    Require(observed[0][e].size()==observed[1][e].size(),"hidden task costs changed candidates");
    for (std::size_t i=0;i<observed[0][e].size();++i) {
      Require(observed[0][e][i].task_index==observed[1][e][i].task_index,"hidden topology changed ranking");
      RequireNear(observed[0][e][i].score,observed[1][e][i].score,"hidden costs changed score");
    }
  }
}

void PositiveDurationFloor() {
  Dag dag;
  AddTimedTask(&dag,0,10,NodeType::kCpu); AddTimedTask(&dag,1,1,NodeType::kGpu);
  AddTimedTask(&dag,2,0,NodeType::kCpu); AddTimedTask(&dag,3,0.5e-9,NodeType::kCpu);
  dag.AddEdge(1,2,0); dag.AddEdge(1,3,0);
  OnlineSimulator simulator(dag,Platform({{0,NodeType::kCpu,1},{1,NodeType::kCpu,1},{2,NodeType::kGpu,1}}));
  MlvpConfig config=UniformConfig(); config.candidate_cap=2;config.max_iterations=1;
  MlvpPolicy policy(config);
  ObserveRun(simulator,[&](const OnlineSimulator& state,std::size_t call)->Rankings {
    if(call==0) { auto rows=EmptyRankings(state);Assign(&rows,state,1,0);Assign(&rows,state,2,1);return rows; }
    auto rankings=policy.Rank(state);
    const double idle=.6*.25e-9+1.8, busy=5.4+.2*.25e-9, mean=(idle+busy)/2;
    const double factor=1-.5*(mean-idle)/mean;
    RequireNear(ScoreFor(rankings,state,0,3),1/(1+factor),"positive half-epsilon duration span");
    throw ObservationComplete{};
  });
}

void InvalidInputDomains() {
  bool failed=false;
  try { Dag dag; dag.AddTask(1,-1,0,NodeType::kCpu); } catch(const std::invalid_argument&) {failed=true;}
  Require(failed,"negative workload accepted");failed=false;
  try { Platform p({{0,NodeType::kCpu,0}}); } catch(const std::invalid_argument&) {failed=true;}
  Require(failed,"zero executor speed accepted");failed=false;
  try { mlvp::DaggenParams p; p.ccr=8; mlvp::GenerateDaggenDot(p); } catch(const std::invalid_argument&) {failed=true;}
  Require(failed,"unsupported raw backend mode accepted");
}

const TestCase kCases[] = {
    {"hidden_dag_and_single_type_rankings", HiddenDagInvariantAndSingleTypeRankings},
    {"positive_duration_floor", PositiveDurationFloor},
    {"invalid_input_domains", InvalidInputDomains},
    {"random_recipient_counts", RandomRecipientCountsAndOneExchange},
    {"tiny_positive_preferences", TinyPositivePreferences},
    {"initial_agreement_threshold", InitialAgreementThreshold},
    {"independent_senders", IndependentSenderOverlap},
    {"sampling_narrow", SamplingNarrow},
    {"sampling_wide", SamplingWide},
    {"sampling_total_executors", SamplingTotalExecutors},
    {"empty_dag", EmptyDag},
    {"stopping_initial", StoppingInitial},
    {"stopping_after_round", StoppingAfterRound},
    {"busy_projection", BusyProjection},
    {"metadata_updates_reset", MetadataUpdatesReset},
    {"data_readiness_reservation", DataReadinessReservation},
    {"baseline_minmin_communication", BaselineMinMinCommunication},
    {"baseline_maxmin_communication", BaselineMaxMinCommunication},
    {"baseline_exact_task_ties", BaselineExactTaskTies},
    {"baseline_exact_claim_tie", BaselineExactClaimTie},
    {"baseline_near_equal_claim_max", BaselineNearEqualClaimMax},
    {"baseline_near_equal_score_order", BaselineNearEqualScoreOrder},
    {"near_coincident_event_order", NearCoincidentEventOrder},
};

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2) {
    std::cerr << "usage: conformance_test [case-name|--list]\n";
    return 2;
  }
  if (argc == 2 && std::string(argv[1]) == "--list") {
    for (const auto& test : kCases) {
      std::cout << test.name << '\n';
    }
    return 0;
  }
  int failures = 0;
  int selected = 0;
  for (const auto& test : kCases) {
    if (argc == 2 && std::string(argv[1]) != test.name) {
      continue;
    }
    ++selected;
    try {
      test.run();
      std::cout << "PASS " << test.name << '\n';
    } catch (const std::exception& error) {
      ++failures;
      std::cerr << "FAIL " << test.name << ": " << error.what() << '\n';
    } catch (...) {
      ++failures;
      std::cerr << "FAIL " << test.name << ": unexpected exception\n";
    }
  }
  if (selected == 0) {
    std::cerr << "unknown conformance case: " << argv[1] << '\n';
    return 2;
  }
  std::cout << selected - failures << '/' << selected << " conformance cases passed\n";
  return failures == 0 ? 0 : 1;
}
