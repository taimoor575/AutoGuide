import json
import struct
import subprocess
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "static" / "models"


def linear(hex_colour):
    values = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [round(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92, 4) for v in values]


def paint(colour, metallic=0.0, roughness=0.5, alpha=1.0):
    return {"colour": linear(colour) + [alpha], "metallic": metallic, "roughness": roughness}


PAINT = {
    "cultus": {"EXT_CarPaint": paint("#e53935", 0.3, 0.3), "In_CarpaintT": paint("#e53935", 0.3, 0.3)},
    "corolla": {"e180body": paint("#d9dee5", 0.6, 0.3)},
    "civic": {
        "carpaint": paint("#2f7df6", 0.5, 0.3),
        "black": paint("#141414", 0.0, 0.6), "tire": paint("#101010", 0.0, 0.9),
        "interior": paint("#202124", 0.0, 0.8),
        "chrome": paint("#e6e6e6", 1.0, 0.12), "mirror": paint("#f0f0f0", 1.0, 0.05),
        "material": paint("#b9bcc2", 1.0, 0.3), "rim_second": paint("#55585e", 1.0, 0.35),
        "brakedisk": paint("#8a8a8a", 1.0, 0.45),
        "clearglass": paint("#e8f0f8", 0.0, 0.05, alpha=0.25), "windowglass": paint("#182024", 0.0, 0.05, alpha=0.6),
        "darkglass": paint("#0a0a0a", 0.0, 0.1, alpha=0.85),
        "orangeglass": paint("#ff8a00", 0.0, 0.2, alpha=0.9), "redglass": paint("#b00000", 0.0, 0.2, alpha=0.9),
        "LicPlate_black": paint("#151515"), "LicPlate_white": paint("#f2f2f2"),
        "LicPlate_blue": paint("#1f3fa0"), "LicPlate_yellow": paint("#e8c21a"),
    },
}

ROOT_MATRIX = {"civic": [0.01, 0, 0, 0,  0, -0.01, 0, 0,  0, 0, -0.01, 0,  0, 0, 0, 1]}


def repaint(car, source, target):
    data = source.read_bytes()
    json_length = struct.unpack("<I", data[12:16])[0]
    document = json.loads(data[20:20 + json_length])
    rest = data[20 + json_length:]

    for material in document["materials"]:
        new = PAINT[car].get(material.get("name"))
        if new:
            pbr = material.setdefault("pbrMetallicRoughness", {})
            pbr["baseColorFactor"] = new["colour"]
            pbr["metallicFactor"] = new["metallic"]
            pbr["roughnessFactor"] = new["roughness"]
            if new["colour"][3] < 1:
                material["alphaMode"] = "BLEND"
    if car in ROOT_MATRIX:
        root = document["scenes"][document.get("scene", 0)]["nodes"][0]
        document["nodes"][root]["matrix"] = ROOT_MATRIX[car]

    new_json = json.dumps(document, separators=(",", ":")).encode("utf-8")
    new_json += b" " * (-len(new_json) % 4)
    total = 12 + 8 + len(new_json) + len(rest)
    target.write_bytes(data[:8] + struct.pack("<I", total)
                       + struct.pack("<I", len(new_json)) + b"JSON" + new_json + rest)


def shrink(source, target):
    subprocess.run(
        f'npx --yes @gltf-transform/cli@4.5.1 optimize "{source}" "{target}" '
        "--compress quantize --simplify true --simplify-error 0.0003 "
        "--texture-compress webp --texture-size 1024 --instance false",
        shell=True, check=True)


if __name__ == "__main__":
    for car in PAINT:
        painted = MODELS / "raw" / f"{car}_painted.glb"
        repaint(car, MODELS / "raw" / f"{car}.glb", painted)
        shrink(painted, MODELS / f"{car}.glb")
        painted.unlink()
        print(f"{car}: {(MODELS / 'raw' / f'{car}.glb').stat().st_size / 1e6:.1f} MB "
              f"-> {(MODELS / f'{car}.glb').stat().st_size / 1e6:.1f} MB")
