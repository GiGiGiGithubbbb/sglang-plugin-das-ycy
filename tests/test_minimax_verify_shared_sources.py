import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_minimax_verify_shared_definitions_match_fixed_source_contract():
    contract = json.loads(
        (ROOT / "tests/contracts/minimax_verify_shared_sources.json").read_text()
    )
    target = ROOT / contract["target"]
    tree = ast.parse(target.read_text())
    for node in ast.walk(tree):
        if getattr(node, "type_params", None) == []:
            node._fields = tuple(
                field for field in node._fields if field != "type_params"
            )
    definitions = {
        node.name: hashlib.sha256(
            ast.dump(node, include_attributes=False).encode()
        ).hexdigest()
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    expected = {
        name: digest
        for source in contract["definitions"]
        for name, digest in source["symbols"].items()
    }
    assert {name: definitions[name] for name in expected} == expected
