"""Download single files from a Kaggle dataset, including `.json` ones the CLI cannot fetch.

Usage: `python tools/kaggle_dataset_file.py OWNER/DATASET OUT_DIR FILE [FILE ...]`

`kaggle datasets download -f some.json` fails with "Extra data: line 2 column 1": the SDK's
`KaggleHttpClient._prepare_response` calls `.json()` on any `application/json` reply to parse it as an
API response, and a JSON(-lines) *file* served with that content type is not one. This sends the SDK's
own prepared, authenticated request and streams the body straight to disk instead. Everything else --
credentials, endpoint, request shape -- is the SDK's.
"""

from __future__ import annotations

import sys
from pathlib import Path


def fetch(dataset: str, out_dir: Path, files: list[str]) -> int:
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    owner, slug = dataset.split("/", 1)
    api = KaggleApi()
    api.authenticate()
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    with api.build_kaggle_client() as kaggle:
        client = kaggle.datasets.dataset_api_client._client
        client._init_session()
        for name in files:
            request = ApiDownloadDatasetRequest()
            request.owner_slug, request.dataset_slug, request.file_name = owner, slug, name
            prepared = client._prepare_request("datasets.DatasetApiService", "DownloadDataset", request)
            settings = client._session.merge_environment_settings(prepared.url, {}, None, None, None)
            settings["stream"] = True
            response = client._session.send(prepared, **settings)
            target = out_dir / Path(name).name
            if response.status_code != 200:
                print(f"  FAIL {name}: HTTP {response.status_code}")
                failures += 1
                continue
            size = 0
            with target.open("wb") as fh:
                for chunk in response.iter_content(1 << 20):
                    fh.write(chunk)
                    size += len(chunk)
            print(f"  ok   {target.name}  {size:,} bytes")
    return failures


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    return 1 if fetch(sys.argv[1], Path(sys.argv[2]), sys.argv[3:]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
