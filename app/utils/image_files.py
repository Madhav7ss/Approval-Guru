"""Save inline (data URI) images such as logos, signatures and chart exports."""
import base64
from pathlib import Path


def save_data_uri(data_uri: str, folder: str | Path, name: str) -> Path:
    """Decode a 'data:image/...;base64,...' string and save it as folder/name.<type>."""
    header, encoded = data_uri.split(",", 1)
    extension = header.split("/")[1].split(";")[0]  # "data:image/png;base64" -> "png"

    target = Path(folder) / f"{name}.{extension}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(base64.b64decode(encoded))
    return target


if __name__ == "__main__":
    # A 1x1 pixel sample; replace it with your own data URI.
    DATA_URI = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
                "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
    print(save_data_uri(DATA_URI, "data/images", "sample"))
