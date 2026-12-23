"""What each SDK's own converter makes of the two answer types, with no model call.

The harness gives Strands and LangGraph one inlined schema (`tool_schema`) so that
neither is judged on its schema converter. This script shows why: it converts
`ScalarTerms` and `QAResponse` with pydantic, with Strands' structured-output converter
and with LangChain's tool converter, and reports two defects per result:

- untyped properties: a property with no type, reference or alternatives left;
- dangling references: a `$ref`, or a discriminator mapping target, whose definition
  is not in the schema.

    uv run python scripts/schema_conversion.py            # the table
    uv run python scripts/schema_conversion.py --json F   # also write the schemas to F
"""

import argparse
import json
from importlib.metadata import version
from typing import Any, cast

from pydantic import BaseModel

from evals.qa.schema import QAResponse
from evals.scalars.schema import ScalarTerms

SHAPING = ("type", "anyOf", "oneOf", "allOf", "$ref", "enum", "const")


def references(node: Any, found: set[str]) -> set[str]:
    """Every `$ref` target and discriminator mapping target under `node`."""
    if isinstance(node, dict):
        for key, value in cast(dict[str, Any], node).items():
            if key == "$ref" and isinstance(value, str):
                found.add(value)
            elif key == "mapping" and isinstance(value, dict):
                found.update(str(v) for v in cast(dict[str, Any], value).values())
            references(value, found)
    elif isinstance(node, list):
        for value in cast(list[Any], node):
            references(value, found)
    return found


def dangling(schema: dict[str, Any]) -> list[str]:
    defined = set(schema.get("$defs") or {}) | set(schema.get("definitions") or {})
    return sorted(r for r in references(schema, set()) if r.rsplit("/", 1)[-1] not in defined)


def untyped(schema: dict[str, Any]) -> list[str]:
    properties = cast(dict[str, Any], schema.get("properties") or {})
    return sorted(
        name for name, spec in properties.items()
        if isinstance(spec, dict) and not any(key in spec for key in SHAPING)
    )


def convert(model: type[BaseModel]) -> dict[str, dict[str, Any]]:
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from strands.tools.structured_output import convert_pydantic_to_tool_spec

    return {
        "pydantic": model.model_json_schema(),
        "strands": convert_pydantic_to_tool_spec(model)["inputSchema"]["json"],
        "langchain": convert_to_openai_tool(model)["function"]["parameters"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", metavar="FILE", help="write every converted schema to FILE")
    args = parser.parse_args()

    versions = {p: version(p) for p in ("pydantic", "strands-agents", "langchain-core", "langchain")}
    print("versions: " + ", ".join(f"{p} {v}" for p, v in versions.items()))
    print()
    print("| Type | Converter | Properties | Untyped properties | Dangling references |")
    print("|---|---|---|---|---|")
    schemas: dict[str, Any] = {"versions": versions}
    for model in (ScalarTerms, QAResponse):
        for converter, schema in convert(model).items():
            schemas[f"{model.__name__}/{converter}"] = schema
            print(
                f"| `{model.__name__}` | {converter} | {len(schema.get('properties') or {})} "
                f"| {len(untyped(schema))} | {len(dangling(schema))} |"
            )
    if args.json:
        with open(args.json, "w") as out:
            json.dump(schemas, out, indent=1, sort_keys=True)
            out.write("\n")
        print(f"\nschemas written to {args.json}")


if __name__ == "__main__":
    main()
