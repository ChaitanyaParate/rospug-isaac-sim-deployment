#!/usr/bin/env python3
"""Audit and optionally localize external USD dependencies for warehouse_ros_pug.usd.

Requires OpenUSD (`pxr`), e.g.:
  ~/isaacsim/env_isaaclab/bin/python scripts/usd_asset_audit.py --audit
  ~/isaacsim/env_isaaclab/bin/python scripts/usd_asset_audit.py --audit --check-urls
  ~/isaacsim/env_isaaclab/bin/python scripts/usd_asset_audit.py --localize-cloud
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import concurrent.futures
import os
from pathlib import Path
import shutil
import sys
import urllib.parse
import urllib.request

try:
    from pxr import Sdf, UsdUtils
except ImportError as exc:
    print(
        "[ERROR] OpenUSD ('pxr') is not installed in this Python interpreter.\n"
        "        Run with your Isaac Sim / usd-core Python, for example:\n"
        "        ~/isaacsim/env_isaaclab/bin/python scripts/usd_asset_audit.py --audit",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = REPO_ROOT / "scenes" / "warehouse_ros_pug.usd"
LOCAL_CLOUD_ROOT = REPO_ROOT / "scenes" / "assets" / "nvidia_6_0"


def collect_layer_refs(layer: Sdf.Layer) -> list[tuple[str, str]]:
    """Collect (prim_or_attr_path, asset_path) entries referenced directly in a layer."""
    entries: list[tuple[str, str]] = []
    for sub in layer.subLayerPaths:
        if sub:
            entries.append(("<sublayer>", sub))

    def _visit(path: Sdf.Path) -> None:
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.PrimSpec):
            for list_name in ("referenceList", "payloadList"):
                lst = getattr(spec, list_name)
                for item in lst.GetAddedOrExplicitItems():
                    if item.assetPath:
                        entries.append((str(path), item.assetPath))
        elif isinstance(spec, Sdf.AttributeSpec):
            val = spec.default
            if isinstance(val, Sdf.AssetPath) and val.path:
                entries.append((str(path), val.path))

    layer.Traverse("/", _visit)
    return entries


def classify_references(scene_path: Path) -> dict[str, list[tuple[Path, str, str]]]:
    """Recursively audit all local USD layers starting at scene_path."""
    results: dict[str, list[tuple[Path, str, str]]] = defaultdict(list)
    visited_layers: set[Path] = set()
    queue: list[Path] = [scene_path.resolve()]

    while queue:
        layer_path = queue.pop(0)
        if layer_path in visited_layers:
            continue
        visited_layers.add(layer_path)

        layer = Sdf.Layer.FindOrOpen(str(layer_path))
        if layer is None:
            results["unopenable_layer"].append((layer_path, "<layer>", str(layer_path)))
            continue

        for owner_path, asset_ref in collect_layer_refs(layer):
            if asset_ref.startswith(("http://", "https://")):
                results["nvidia_s3_cloud"].append((layer_path, owner_path, asset_ref))
            elif asset_ref.endswith(".mdl") and "/" not in asset_ref and "\\" not in asset_ref:
                results["builtin_mdl"].append((layer_path, owner_path, asset_ref))
            elif os.path.isabs(asset_ref) or asset_ref.startswith("~"):
                results["absolute_path"].append((layer_path, owner_path, asset_ref))
            else:
                resolved = (layer_path.parent / asset_ref).resolve()
                if resolved.exists():
                    results["local_resolved"].append((layer_path, owner_path, asset_ref))
                    if resolved.suffix.lower() in (".usd", ".usda", ".usdc"):
                        queue.append(resolved)
                else:
                    results["local_missing"].append((layer_path, owner_path, asset_ref))

    return results


def check_cloud_urls(urls: set[str]) -> tuple[list[tuple[str, int, int]], list[tuple[str, str]]]:
    """Perform parallel HTTP HEAD checks on cloud URLs."""
    def _head(url: str):
        req = urllib.request.Request(url, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return (url, resp.status, int(resp.headers.get("Content-Length", 0)), None)
        except Exception as exc:
            return (url, 0, 0, str(exc))

    ok: list[tuple[str, int, int]] = []
    err: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for url, status, size, exc_str in pool.map(_head, sorted(urls)):
            if exc_str is None and 200 <= status < 400:
                ok.append((url, status, size))
            else:
                err.append((url, exc_str or f"HTTP {status}"))
    return ok, err


def localize_cloud_assets(scene_path: Path, dest_root: Path) -> int:
    """Download external HTTPS assets under scenes/assets/ and rewrite USD refs."""
    dest_root.mkdir(parents=True, exist_ok=True)
    visited_layers: set[Path] = set()
    layer_queue: list[Path] = [scene_path.resolve()]
    downloaded: dict[str, Path] = {}

    def _local_path_for_url(url: str) -> Path:
        parsed = urllib.parse.urlparse(url)
        rel = parsed.path.lstrip("/")
        prefix = "Assets/Isaac/6.0/"
        if rel.startswith(prefix):
            rel = rel[len(prefix) :]
        return dest_root / rel

    def _download(url: str) -> Path:
        if url in downloaded:
            return downloaded[url]
        target = _local_path_for_url(url)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            print(f"  [DL] {url} -> {target.relative_to(REPO_ROOT)}")
            with urllib.request.urlopen(url, timeout=30) as resp, open(target, "wb") as out:
                shutil.copyfileobj(resp, out)
        downloaded[url] = target
        return target

    while layer_queue:
        layer_path = layer_queue.pop(0)
        if layer_path in visited_layers:
            continue
        visited_layers.add(layer_path)

        layer = Sdf.Layer.FindOrOpen(str(layer_path))
        if layer is None:
            print(f"[ERROR] Cannot open layer {layer_path}", file=sys.stderr)
            return 1

        modified = False

        # Sublayers
        new_sublayers = []
        for sub in layer.subLayerPaths:
            if sub.startswith(("http://", "https://")):
                local_file = _download(sub)
                rel = os.path.relpath(local_file, layer_path.parent)
                rel = "./" + rel if not rel.startswith(".") else rel
                new_sublayers.append(rel)
                if local_file.suffix.lower() in (".usd", ".usda", ".usdc"):
                    layer_queue.append(local_file.resolve())
                modified = True
            else:
                new_sublayers.append(sub)
                cand = (layer_path.parent / sub).resolve()
                if cand.exists() and cand.suffix.lower() in (".usd", ".usda", ".usdc"):
                    layer_queue.append(cand)
        if modified:
            layer.subLayerPaths = new_sublayers

        def _rewrite_spec(path: Sdf.Path) -> None:
            nonlocal modified
            spec = layer.GetObjectAtPath(path)
            if isinstance(spec, Sdf.PrimSpec):
                for list_name in ("referenceList", "payloadList"):
                    lst = getattr(spec, list_name)
                    items = list(lst.GetAddedOrExplicitItems())
                    changed_items = []
                    list_changed = False
                    for item in items:
                        if item.assetPath.startswith(("http://", "https://")):
                            local_file = _download(item.assetPath)
                            rel = os.path.relpath(local_file, layer_path.parent)
                            rel = "./" + rel if not rel.startswith(".") else rel
                            changed_items.append(
                                Sdf.Reference(rel, item.primPath, item.layerOffset, item.customData)
                                if list_name == "referenceList"
                                else Sdf.Payload(rel, item.primPath, item.layerOffset)
                            )
                            if local_file.suffix.lower() in (".usd", ".usda", ".usdc"):
                                layer_queue.append(local_file.resolve())
                            list_changed = True
                            modified = True
                        else:
                            cand = (layer_path.parent / item.assetPath).resolve()
                            if item.assetPath and cand.exists() and cand.suffix.lower() in (".usd", ".usda", ".usdc"):
                                layer_queue.append(cand)
                            changed_items.append(item)
                    if list_changed:
                        lst.ClearEdits()
                        lst.explicitItems = changed_items
            elif isinstance(spec, Sdf.AttributeSpec):
                val = spec.default
                if isinstance(val, Sdf.AssetPath) and val.path.startswith(("http://", "https://")):
                    local_file = _download(val.path)
                    rel = os.path.relpath(local_file, layer_path.parent)
                    rel = "./" + rel if not rel.startswith(".") else rel
                    spec.default = Sdf.AssetPath(rel)
                    modified = True

        layer.Traverse("/", _rewrite_spec)
        if modified:
            layer.Save()
            print(f"[SAVED] Updated layer with local relative paths: {layer_path}")

    print(f"[DONE] Localized {len(downloaded)} external asset files under {dest_root}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit or localize USD dependencies for ROSpug Isaac Sim scene.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE, help="Root USD scene path")
    parser.add_argument("--audit", action="store_true", help="Audit references and fail if broken local/absolute refs exist")
    parser.add_argument("--check-urls", action="store_true", help="Verify HTTP reachability and sizes of cloud S3 assets")
    parser.add_argument(
        "--localize-cloud",
        action="store_true",
        help="Download all cloud S3 textures/MDLs/USDs under scenes/assets/nvidia_6_0/ and rewrite USD links",
    )
    parser.add_argument("--dest", type=Path, default=LOCAL_CLOUD_ROOT, help="Destination dir for --localize-cloud")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scene = args.scene.resolve()
    if not scene.is_file():
        print(f"[ERROR] USD file not found: {scene}", file=sys.stderr)
        return 1

    if args.localize_cloud:
        rc = localize_cloud_assets(scene, args.dest.resolve())
        if rc != 0:
            return rc

    results = classify_references(scene)
    local_ok = sorted({(str(l.relative_to(REPO_ROOT)), ref) for l, _, ref in results["local_resolved"]})
    local_bad = sorted({(str(l.relative_to(REPO_ROOT)), owner, ref) for l, owner, ref in results["local_missing"]})
    abs_bad = sorted({(str(l.relative_to(REPO_ROOT)), owner, ref) for l, owner, ref in results["absolute_path"]})
    builtin_mdl = sorted({ref for _, _, ref in results["builtin_mdl"]})
    cloud_urls = sorted({ref for _, _, ref in results["nvidia_s3_cloud"]})

    print("=" * 72)
    print(f"USD Asset Portability Audit: {scene.relative_to(REPO_ROOT)}")
    print("=" * 72)
    print(f"  Local resolved relative refs : {len(local_ok)}")
    for l_rel, ref in local_ok:
        print(f"    OK  [{l_rel}] -> {ref}")
    print(f"  Built-in MDL shaders         : {len(builtin_mdl)} ({', '.join(builtin_mdl) or 'none'})")
    print(f"  Cloud NVIDIA Isaac 6.0 URLs  : {len(cloud_urls)}")
    print(f"  Broken local refs            : {len(local_bad)}")
    for l_rel, owner, ref in local_bad:
        print(f"    ERR [{l_rel}] {owner} -> {ref}")
    print(f"  Non-portable absolute refs   : {len(abs_bad)}")
    for l_rel, owner, ref in abs_bad:
        print(f"    ERR [{l_rel}] {owner} -> {ref}")

    if args.check_urls and cloud_urls:
        ok_urls, err_urls = check_cloud_urls(set(cloud_urls))
        total_mb = sum(sz for _, _, sz in ok_urls) / 1e6
        print(f"  Cloud URL HTTP HEAD check    : {len(ok_urls)}/{len(cloud_urls)} reachable ({total_mb:.2f} MB)")
        for url, err in err_urls[:10]:
            print(f"    ERR {err}: {url}")
        if err_urls:
            return 2

    if local_bad or abs_bad or results["unopenable_layer"]:
        return 1
    print("AUDIT PASSED: Zero broken local references or hardcoded personal paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

