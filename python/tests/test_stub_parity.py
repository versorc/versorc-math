import ast
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import versorc_math as vm


class TestStubParity(unittest.TestCase):
    def _assert_stub_matches(self, pyi_rel: str, runtime_obj, skip_classes=()):
        pyi_path = Path(__file__).resolve().parents[1] / "versorc_math" / pyi_rel
        tree = ast.parse(pyi_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                if node.name in skip_classes:
                    continue
                self.assertTrue(
                    hasattr(runtime_obj, node.name),
                    f"{pyi_rel}: missing runtime class {node.name}",
                )
                cls = getattr(runtime_obj, node.name)
                stub_methods = {
                    n.name
                    for n in node.body
                    if isinstance(n, ast.FunctionDef) and not n.name.startswith("__")
                }
                stub_props = {
                    n.target.id
                    for n in node.body
                    if isinstance(n, ast.AnnAssign)
                    and isinstance(n.target, ast.Name)
                    and not n.target.id.startswith("__")
                }
                rt_methods = {
                    k
                    for k in dir(cls)
                    if not k.startswith("_") and callable(getattr(cls, k, None))
                }
                rt_props = {
                    k
                    for k in dir(cls)
                    if not k.startswith("_") and not callable(getattr(cls, k, None))
                }
                if issubclass(cls, BaseException):
                    rt_methods -= {"add_note", "with_traceback"}
                    rt_props -= {"args"}
                self.assertEqual(
                    sorted(stub_methods - rt_methods),
                    [],
                    f"{pyi_rel}: {node.name} methods only in stub",
                )
                self.assertEqual(
                    sorted(rt_methods - stub_methods),
                    [],
                    f"{pyi_rel}: {node.name} methods missing from stub",
                )
                self.assertEqual(
                    sorted(stub_props - rt_props),
                    [],
                    f"{pyi_rel}: {node.name} properties only in stub",
                )
                self.assertEqual(
                    sorted(rt_props - stub_props),
                    [],
                    f"{pyi_rel}: {node.name} properties missing from stub",
                )
            elif isinstance(node, ast.FunctionDef):
                self.assertTrue(
                    hasattr(runtime_obj, node.name),
                    f"{pyi_rel}: missing runtime function {node.name}",
                )

    def test_all_pyi_stubs_match_runtime(self):
        self._assert_stub_matches("_versorc_math.pyi", vm._versorc_math)
        self._assert_stub_matches("stat_manifold.pyi", vm.stat_manifold)
        self._assert_stub_matches("manifold_grid.pyi", vm.manifold_grid)
        self._assert_stub_matches("latent_geometry.pyi", vm.latent_geometry)
        self._assert_stub_matches("workflows.pyi", vm.workflows)
        from versorc_math import cli as vm_cli
        self._assert_stub_matches("cli.pyi", vm_cli)


if __name__ == "__main__":
    unittest.main()
