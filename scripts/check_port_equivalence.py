"""Re-runs the source comparison behind docs/PORTING.md.

Downloads the Stable-Baselines3 / SB3-contrib versions Lattice was written for (1.6.1 / 1.6.0),
then compares, ignoring docstrings and type hints, every base-class method that Lattice
inherits or calls against the installed versions. Prints SAME or the differing lines.

Usage:  python scripts/check_port_equivalence.py
"""
import ast
import difflib
import importlib.util
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

CHECKS = [
    ("stable_baselines3/common/distributions.py", "Distribution", ["get_actions", "actions_from_params"]),
    ("stable_baselines3/common/distributions.py", "DiagGaussianDistribution",
     ["__init__", "sample", "mode", "actions_from_params", "log_prob_from_params"]),
    ("stable_baselines3/common/distributions.py", "StateDependentNoiseDistribution",
     ["__init__", "mode", "actions_from_params", "log_prob_from_params", "sample_weights"]),
    ("stable_baselines3/common/policies.py", "ActorCriticPolicy",
     ["_build", "_get_action_dist_from_latent", "reset_noise", "evaluate_actions", "get_distribution"]),
    ("sb3_contrib/common/recurrent/policies.py", "RecurrentActorCriticPolicy",
     ["forward", "evaluate_actions", "get_distribution", "_process_sequence", "predict_values", "_predict"]),
    ("sb3_contrib/ppo_recurrent/ppo_recurrent.py", "RecurrentPPO", ["collect_rollouts", "train"]),
]


class _Strip(ast.NodeTransformer):
    def visit_FunctionDef(self, n):
        self.generic_visit(n)
        n.returns = None
        for a in n.args.args + n.args.kwonlyargs:
            a.annotation = None
        if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            n.body = n.body[1:] or [ast.Pass()]
        return n

    def visit_AnnAssign(self, n):
        return ast.Assign(targets=[n.target], value=n.value or ast.Constant(None), lineno=n.lineno)


def methods(path, cls):
    tree = _Strip().visit(ast.parse(Path(path).read_text()))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {m.name: ast.unparse(m) for m in node.body if isinstance(m, ast.FunctionDef)}
    return {}


def main():
    site = Path(importlib.util.find_spec("stable_baselines3").origin).parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps",
                        "stable-baselines3==1.6.1", "sb3-contrib==1.6.0", "-d", tmp], check=True)
        old = Path(tmp) / "x"
        for whl in Path(tmp).glob("*.whl"):
            zipfile.ZipFile(whl).extractall(old)
        for rel, cls, names in CHECKS:
            o, n = methods(old / rel, cls), methods(site / rel, cls)
            for name in names:
                if o.get(name) == n.get(name):
                    print(f"SAME  {cls}.{name}")
                else:
                    print(f"DIFF  {cls}.{name}")
                    diff = difflib.unified_diff((o.get(name) or "").splitlines(),
                                                (n.get(name) or "").splitlines(), lineterm="", n=0)
                    print("\n".join("      " + line for line in list(diff)[2:]))


if __name__ == "__main__":
    main()
