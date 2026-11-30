from pathlib import Path

from huggingface_hub import snapshot_download

# 지정한 버전의 KoRAG 배포 파일을 원래 이름과 폴더 구조로 내려받음.
snapshot_download(
    repo_id="LDCC/korag",
    repo_type="dataset",
    revision="f69d65face57630d3f784f35d37e8174bcd8fc97",
    local_dir=Path(__file__).resolve().parent / "raw",
)