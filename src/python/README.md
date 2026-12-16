# FedOps: Federated Learning Lifecycle Operations Management Platform
  

<p align="center">
    <a href="http://ccljhub.gachon.ac.kr:40020/">FedOps</a> |
    <a href="https://join.slack.com/t/fedopshq/shared_invite/zt-1xvo9pkm8-drLEdtOT1_vNbcXoxGmQ5A">Slack</a> |
    <a href="https://www.linkedin.com/company/89975476/admin/">LinkedIn</a> |
    <a href="https://sites.google.com/view/keylee/">CCL Site</a> |
    <a href="https://www.youtube.com/watch?v=9Ns0q4zHfLk/">Youtube</a>
    <br /><br />
</p>


[![GitHub license](https://img.shields.io/github/license/adap/flower)](https://github.com/gachon-CCLab/FedOps/blob/main/LICENSE)
[![Slack](https://img.shields.io/badge/Chat-Slack-red)](https://join.slack.com/t/fedopshq/shared_invite/zt-1xvo9pkm8-drLEdtOT1_vNbcXoxGmQ5A)


FedOps (`fedops`) is a platform that helps organizations effectively manage and coordinate their federated learning operations:

* **FLScalize**: It simplifies the application of data and models in a FL environment by leveraging Flower's Client and Server.

* **Manager**: The manager oversees and manages the real-time FL progress of both clients and server

* **CE/CS**: Contribution Evaluation and Client Selection processes based on their performance.

* **CI/CD/CFL**: the CI/CD/CFL system seamlessly integrates with a Code Repo, 
enabling code deployment to multiple clients and servers for continuous or periodic federated learning.


* **Monitoring**: The FL dashboard is available for monitoring and observing the lifecycle of FL clients and server


## FedOps Tutorial

FedOps has developed a web service to manage the lifecycle operations of federated learning on real devices.
* **Install FedOps Library**
```bash
$ pip install fedops
```

### Run FedOps Agent Studio

Docker Desktop 또는 Docker Engine이 설치된 환경에서 다음 명령으로 실행합니다.

```bash
fedops run agent-studio
```

Apple Silicon Mac에서는 처음에 네이티브 실행을 신뢰할지 묻습니다. 동의하면
Docker에서 지정된 공식 Studio 이미지의 앱 파일만 가져와 별도 Python 3.12 환경을
준비합니다. 개발 저장소는 필요하지 않습니다. 첫 설치에는 인터넷과 Docker가 필요하며
llama-cpp-python 빌드 시 Xcode Command Line Tools와 CMake가 필요할 수 있습니다.
같은 이미지에서는 이후 동의와 설치를 재사용합니다. 네이티브 버전은 CLI에 고정되므로
최신 버전을 사용하려면 fedops 패키지를 업데이트합니다.

- **신뢰한 Task만 실행하세요.** 네이티브 Task는 Docker 격리 없이 Mac 사용자 권한으로 실행됩니다.
  실행 전 MPS 순전파·역전파를 확인합니다. 실제 Task도 MPS를 지원해야 합니다.
- 기본 주소는 Docker와 같은 http://localhost:24368 입니다. 시작 로그 출력 후 백그라운드에서 실행되며
  네이티브 서버 로그는 `~/.fedops-agent-studio/runtime/native/studio.log`에 기록됩니다.
  다른 웹 포트가 필요하면 `fedops run agent-studio --port 24388`처럼 지정합니다.
  네이티브 Agent 포트는 24500–24599로 고정되므로 기존 네이티브 Studio는 먼저 종료하세요.
- Docker와 네이티브 모두 `~/fedops-workspace`를 사용합니다. 같은 서버와 계정으로
  로그인하면 같은 프로젝트와 Agent가 표시됩니다. 같은 작업공간의 Studio는 하나씩 실행하세요.
  Python 실행 환경과 동기화 상태만 OS·아키텍처·가속기별로 분리합니다. 기존 .venv는 덮어쓰지
  않으며, 새 환경에서 Task를 처음 실행하기 전 Sync environment를 진행하세요.
- 이전 네이티브 전용 자료는 자동 병합하지 않습니다. 필요한 경우
  `fedops run agent-studio --workspace ~/fedops-workspace-native`로 따로 열 수 있습니다.
- 동의를 거부하거나 동의 기록이 없는 비대화형 실행, MPS 연산 검사 실패,
  사용자 지정 이미지·컨테이너에서는 Docker 경로를 사용합니다.

Docker 경로에서는 OS와 CPU architecture에 맞는
`gachonccl/fedops-agent-studio:latest` 이미지를 확인하고,
`~/fedops-workspace`를 로컬 Workspace로 연결한 뒤 브라우저를 엽니다.
Task별 Python 환경과 데이터는 Workspace에 유지하고, 반복 환경 Sync에 사용하는 uv
package/Python cache는 `fedops-agent-studio-uv` Docker volume에 보존합니다. 따라서
컨테이너와 이미지가 교체되어도 cache를 재사용하며, 특히 Windows Docker Desktop에서
불필요한 재다운로드와 압축 해제 비용을 줄입니다.
Linux·Windows/WSL에서는 컨테이너의 NVIDIA GPU 접근을 검사합니다. Linux에서는
AMD/Intel 장치도 확인하며, 사용할 수 있는 장치가 없으면 CPU로 실행합니다.
실제 가속 여부는 Task 환경 동기화 후 확인하세요.

기본 Docker bind address는 `0.0.0.0`입니다. 따라서 같은 실행으로
`localhost`, `127.0.0.1`, 호스트의 LAN IP에서 접속할 수 있습니다. 호스트
네트워크에 공개되므로 OS firewall에서 허용 범위를 관리해야 합니다. 로컬 장치에서만
접속하려면 다음 옵션을 사용합니다.

```bash
fedops run agent-studio --bind-address 127.0.0.1
```

실제 컨테이너를 변경하지 않고 실행 구성을 먼저 확인할 수 있습니다.

```bash
fedops run agent-studio --dry-run
```

Workspace, Studio port 또는 GPU 모드를 명시하려면 다음 옵션을 사용합니다.

```bash
fedops run agent-studio --workspace ~/fedops-workspace --port 24368 --gpu auto
```

실행 상태와 접속 주소를 확인하거나 종료합니다. 상태 조회는 Docker를 시작하지 않습니다.

```bash
fedops status agent-studio
fedops stop agent-studio
```

이전 버전의 포그라운드 실행은 기존 터미널에서 Ctrl+C로 먼저 종료하세요.
개발 체크아웃을 직접 지정한 `--trusted-native-studio`도 포그라운드 전용입니다.

폴더 열기만 실패하면 **Docker가 실행 중인 컴퓨터**의 터미널에서 다음 명령으로
호스트 연결을 복구하고 컨테이너 내부에서 연결을 확인합니다. 이미지 다운로드나
Studio 재시작 없이 현재 Workspace와 포트를 사용합니다.

```bash
fedops run agent-studio --repair-host
```

`--repair-host`는 FedOps 패키지 1.1.30.18부터 지원합니다.
이 옵션이 없다면 해당 버전 배포 후 `python -m pip install -U fedops`로 호스트의 FedOps를 업데이트합니다.
Docker 이미지 업데이트와 호스트에 설치된 FedOps 업데이트는 별개입니다.
PC 재부팅 후 Docker에서 컨테이너만 자동 시작됐다면 위 복구 명령이나
`fedops run agent-studio`로 호스트 프로그램도 시작해야 합니다.
원격 브라우저로 접속한 경우 폴더는 브라우저 컴퓨터가 아니라 Docker 호스트에서 열립니다.
연결 시간 초과가 계속되면 해당 호스트의 방화벽/VPN 설정을 확인합니다.
Linux에서 폴더 창을 열려면 그래픽 데스크톱과 `xdg-open`이 필요합니다.

### Real Devices
* [Start FedOps Silo](https://github.com/gachon-CCLab/FedOps/tree/main/silo/examples/torch)
* [Start FedOps Mobile](https://github.com/gachon-CCLab/FedOps/tree/main/mobile/examples)

### Single Machine
* [Start FedOps Simualtion](https://github.com/gachon-CCLab/FedOps/tree/main/simulation/examples)



## Community

<a href="https://github.com/gachon-CCLab/FedOps/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=gachon-CCLab/FedOps" />
</a>

## Paper
<a href="https://ieeexplore.ieee.org/document/10122960">**FLScalize: Federated Learning Lifecycle Management**</a>

```bibtex
@article{Cognitive Computing Lab,
  title={FLScalize: Federated Learning Lifecycle Management},
  author={Semo Yang; Jihwan Moon; Jinsoo Kim; Kwangkee Lee; Kangyoon Lee}, 
  journal={IEEE Access},
  Page(s)={47212 - 47222}
  DOI={10.1109/ACCESS.2023.3275439}
  year={2023}
}
```


## Support
For any questions or issues, please contact the FedOps support team at <U>***gyom1204@gachon.ac.kr***</U>
