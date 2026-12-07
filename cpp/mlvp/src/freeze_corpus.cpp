#include "mlvp/core.hpp"
#include "mlvp/cli_utils.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace {

struct Options {
  std::string out_root;
  std::vector<int> workspaces = {1, 2, 3, 4};
  std::string daggen_binary = "./daggen/daggen";
  mlvp::TypeAssignmentStrategy type_strategy = mlvp::TypeAssignmentStrategy::kAlphaBased;
  std::size_t train_per_class = 3;
  std::size_t eval_per_class = 10;
  std::uint32_t seed = mlvp::kDefaultSeed;
  bool overwrite = false;
  int backend_mode = -1;
};

void PrintUsage() {
  std::cout
      << "Usage: mlvp_freeze_corpus --out-root DIR [--workspace 1,2,3,4]\n"
      << "                         [--assign-types random|alpha] [--train-per-class N]\n"
      << "                         [--eval-per-class N] [--seed N] [--daggen-binary PATH]\n"
      << "                         [--overwrite]\n";
}

Options ParseArgs(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for " + name);
      }
      return argv[++i];
    };

    if (arg == "--out-root") {
      options.out_root = next(arg);
    } else if (arg == "--workspace") {
      options.workspaces = mlvp::SplitCsvInts(next(arg));
    } else if (arg == "--assign-types") {
      options.type_strategy = mlvp::ParseTypeAssignmentStrategy(next(arg));
    } else if (arg == "--train-per-class") {
      options.train_per_class = static_cast<std::size_t>(std::stoul(next(arg)));
    } else if (arg == "--eval-per-class") {
      options.eval_per_class = static_cast<std::size_t>(std::stoul(next(arg)));
    } else if (arg == "--seed") {
      options.seed = static_cast<std::uint32_t>(std::stoul(next(arg)));
    } else if (arg == "--daggen-binary") {
      options.daggen_binary = next(arg);
    } else if (arg == "--backend-mode") {
      options.backend_mode = std::stoi(next(arg));
    } else if (arg == "--overwrite") {
      options.overwrite = true;
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage();
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }

  if (options.out_root.empty()) {
    throw std::invalid_argument("--out-root is required");
  }
  if (options.workspaces.empty()) {
    throw std::invalid_argument("At least one workspace must be selected");
  }
  if (options.backend_mode < 0 || options.backend_mode > 3)
    throw std::invalid_argument("Select --backend-mode 0..3 or supply frozen graphs");
  return options;
}

std::string InstanceName(int dag_size, const mlvp::TopologyClass& topology,
                         std::size_t index) {
  std::ostringstream name;
  name << "n" << dag_size << '_' << mlvp::TopologyClassKey(topology)
       << '_' << std::setw(4) << std::setfill('0') << index
       << ".dot";
  return name.str();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseArgs(argc, argv);

    const std::vector<mlvp::TopologyClass> topologies = mlvp::MlvpTopologyClasses();

    for (int workspace_id : options.workspaces) {
      const std::filesystem::path workspace_dir =
          mlvp::WorkspaceDir(options.out_root, workspace_id);
      const std::filesystem::path train_dir = workspace_dir / "train";
      const std::filesystem::path eval_dir = workspace_dir / "eval";
      std::filesystem::create_directories(train_dir);
      std::filesystem::create_directories(eval_dir);

      const mlvp::Platform platform =
          mlvp::MakeMlvpWorkspace(workspace_id,
                                  options.seed + static_cast<std::uint32_t>(workspace_id));
      const std::filesystem::path platform_path = workspace_dir / "platform.csv";
      mlvp::EnsureWritablePath(platform_path, options.overwrite);
      mlvp::SavePlatformCsv(platform, platform_path.string());

      const std::filesystem::path manifest_path = workspace_dir / "manifest.csv";
      mlvp::EnsureWritablePath(manifest_path, options.overwrite);
      std::ofstream manifest(manifest_path);
      std::ofstream fingerprints(workspace_dir / "fingerprints.csv");
      fingerprints << "split,path,graph_id,platform_id\n";
      manifest << "split,path,n,fat,density,regularity,jump,ccr,index\n";
      std::ofstream profile(workspace_dir / "generation-profile.txt");
      profile << "profile=explicit-raw-mode\nbackend_mode=" << options.backend_mode
              << "\nnominal_ccr_labels=0.2,0.8\nseed=" << options.seed << "\n";

      mlvp::DaggenParams params;
      params.binary = options.daggen_binary;
      params.n = mlvp::MlvpDagSizeForWorkspace(workspace_id);

      std::size_t global_instance_offset = 0;
      for (const mlvp::TopologyClass& topology : topologies) {
        params.fat = topology.fat;
        params.density = topology.density;
        params.regular = topology.regularity;
        params.jump = topology.jump;
        params.ccr = options.backend_mode;
        const std::size_t total = options.train_per_class + options.eval_per_class;
        for (std::size_t idx = 0; idx < total; ++idx) {
          mlvp::Dag dag = mlvp::GenerateDaggenDag(params);
          const std::uint32_t instance_seed =
              options.seed + static_cast<std::uint32_t>(
                                 workspace_id * 100000 + global_instance_offset);
          if (mlvp::HasUnknownNodeTypes(dag)) {
            mlvp::AssignNodeTypes(
                &dag,
                options.type_strategy,
                instance_seed);
          }

          const bool is_train = idx < options.train_per_class;
          const std::string split = is_train ? "train" : "eval";
          const std::filesystem::path split_dir = is_train ? train_dir : eval_dir;
          const std::string file_name = InstanceName(params.n, topology, idx);
          const std::filesystem::path out_path = split_dir / file_name;
          mlvp::EnsureWritablePath(out_path, options.overwrite);

          std::ofstream output(out_path);
          output << mlvp::ToDotText(dag);
          fingerprints << split << "," << file_name << "," << mlvp::GraphFingerprint(dag)
                       << "," << mlvp::PlatformFingerprint(platform) << "\n";

          manifest << split << ','
                   << out_path.filename().string() << ','
                   << params.n << ','
                   << topology.fat << ','
                   << topology.density << ','
                   << topology.regularity << ','
                   << topology.jump << ','
                   << topology.ccr << ','
                   << idx << '\n';
          ++global_instance_offset;
        }
      }

      std::cout << "froze WS" << workspace_id
                << " n=" << params.n
                << " train=" << (topologies.size() * options.train_per_class)
                << " eval=" << (topologies.size() * options.eval_per_class)
                << " -> " << workspace_dir << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
