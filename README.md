## [![Generic badge](https://img.shields.io/badge/LANG-RU-blue.svg)](https://github.com/rosteleset/falprs/blob/main/README_ru.md) FALPRS Project Description
This project is a replacement for the [old one](https://github.com/rosteleset/frs). Key differences:
* PostgreSQL is used as the DBMS.
* The project is written in Rust without unsafe code and uses [Tokio](https://tokio.rs) — an open-source asynchronous runtime.
* Strict data type compliance in [API](https://rosteleset.github.io/falprs/) requests. For example, if a numeric field is expected, it must not be enclosed in quotes.
* Added license plate recognition system (LPRS).

### Table of Contents
* [LPRS](#lprs)
  * [Neural Network Models Used](#lprs_used_dnn)
  * [General Scheme of Interaction with LPRS](#lprs_scheme)
  * [Automatic Plate Banning](#lprs_auto_ban)
* [FRS](#frs)
  * [Neural Network Models Used](#frs_used_dnn)
  * [General Scheme of Interaction with FRS](#frs_scheme)
* [Project Build and Configuration](#build_and_setup_falprs)
   * [System Requirements](#system_requirements)
   * [NVIDIA Driver Installation](#install_drivers)
   * [Docker Engine Installation](#install_de)
   * [NVIDIA Container Toolkit Installation](#install_ct)
   * [PostgreSQL Installation](#install_pg)
   * [Environment Variables](#env_vars)
   * [Initializing PostgreSQL](#init_postgresql)
   * [Building the Project](#build_falprs)
   * [Creating TensorRT Plans for Neural Network Models](#create_models)
   * [Project Configuration](#config_falprs)
   * [Managing Video Stream Groups](#vstream_groups)
* [Project Update](#update_falprs)
* [Examples](#examples)
   * [LPRS](#lprs_examples)
   * [FRS](#frs_examples)
* [Tests](#tests)
   * [LPRS](#lprs_tests)
   * [FRS](#frs_tests)
   * [Service Endpoints](#service_tests)
   * [Rust Unit Tests](#rust_unit_tests)
   * [Stress Tests](#stress_tests)
* [Data Synchronization with the Deprecated FRS Project](#frs_sync_data)
* [Examples of CPU and GPU Load Charts](#cpu_gpu_load)

<a id="lprs"></a>
## LPRS

LPRS recognizes the plate formats shown below and detects special vehicles equipped with sirens, including ambulances, rescue vehicles, and police cars.

| Country | Standard (single-line) plate | Square (two-line) plate |
|---|---|---|
| Russia | <img src="./docs/ru1.webp" width="240" alt="Russian single-line plate A123BC 77"><br>Type 1 (GOST R 50577-93) | <img src="./docs/ru1a.webp" width="160" alt="Russian two-line plate A123BC 77"><br>Type 1A (GOST R 50577-2018) |
| Armenia | <img src="./docs/am1.webp" width="240" alt="Armenian single-line plate 12 AA 345"><br>Type 1 (AST 110-2014)[^am-plates] | <img src="./docs/am1a.webp" width="160" alt="Armenian two-line plate 12 AA 345"><br>Type 1.1 (AST 110-2014)[^am-plates] |
| Belarus | <img src="./docs/by1.webp" width="240" alt="Belarusian single-line plate 1234 AB-7"><br>Type 1 (STB 914-99)[^by-plates] | — |

[^am-plates]: [AST 110-2014 — Licence plates for vehicles. Types and main sizes. Technical requirements](https://www.armstandard.am/en/standart/2824). Both layouts are illustrated in [Form No. 1 of Armenian Government Decision No. 1251-N](https://www.translation-centre.am/pdf/Translat/HH_Kar_Var/1251_Voroshum/Voroshum_1251_N_en.pdf#page=74).
[^by-plates]: [STB 914-99 — Licence and distinctive plates for vehicles. Types and main sizes, technical requirements, test methods](https://www.rendszam.guru/data/by/znaki-registracionnye.pdf#page=13), Figure A.1.

<a id="lprs_used_dnn"></a>
### Neural Network Models Used
The service works with five neural networks: VDNet, VCNet, LPDNet, LPCNet, and LPRNet. VDNet is designed to search for vehicles in the captured image from the video camera. VCNet determines whether each found vehicle is a special vehicle. LPDNet is designed to search for license plates. LPCNet classifies the found plates. LPRNet is designed for plate recognition from the data obtained by LPDNet. The VDNet, LPDNet, and LPRNet models are trained using [Ultralytics](https://github.com/ultralytics/ultralytics). VCNet and LPCNet both use FastViT-SA12 with a 256×256 input. LPCNet distinguishes single-line and two-line Russian and Armenian plates and single-line Belarusian plates.
The experimental vehicle footprint detection (the `detectVehicleFootprints` method) uses the **uodnet** model: [UrbanOmniDetect-2](https://github.com/mkturkcan/urbanomnidetect) L, a YOLO26 detector that also regresses the 3D cuboid of each vehicle. The model is distributed under the [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0) license.
[NVIDIA Triton Inference Server](https://developer.nvidia.com/triton-inference-server) is used for neural network inference.

<a id="lprs_scheme"></a>
### General Scheme of Interaction with LPRS 
The [API](https://rosteleset.github.io/falprs/) is used to interact with the service, a detailed description of which is in the repository in the **docs/openapi.yaml** file. First, you need to register the video streams that the system will work with. The **addStream** API method is used for this. Main parameters:
- **streamId** — internal identifier for your backend (external for LPRS) for the video stream;
- **config** — configuration parameters.
Example request body:
```json
{
  "streamId": "1234",
  "config": {
    "screenshot-url": "https://my.video.stream/capture",
    "callback-url": "https://my.host/callback?streamId=1"
  }
}
```
Now LPRS knows that frame capture should be done using the specified **screenshot-url** parameter, and upon detection of special vehicles or license plate recognition, send brief information via HTTP POST to the **callback-url**.
To start LPRS processing frames, call the **startWorkflow** API method.
Example request body:
```json
{
  "streamId": "1234"
}
```
The system will start a cyclic process: capturing a frame, processing it with neural networks, and sending information to the **callback-url** if required. Then a pause for some time, and capturing a frame again, processing, etc. To stop the process, call the **stopWorkflow** API method.
Example request body:
```json
{
  "streamId": "1234"
}
```
To reduce system load, we recommend calling **startWorkflow** and **stopWorkflow**, for example, in accordance with the camera's video analytics: motion detector, line crossing, intrusion detection, etc. When receiving brief information about recognized plates, your backend should process it. For example, check the obtained plates against the allowed list and open the gates or simply ignore them. Plate recognition events are stored in LPRS for some time. If full event information is required, use the **getEventData** API method.
The **removeStream** API method is used to delete a video stream. Use **listStreams** to get information about the video streams registered in LPRS.

<a id="lprs_auto_ban"></a>
### Automatic Plate Banning
To prevent callback request spamming, a two-stage plate banning is used. If the system sees a plate for the first time, it will end up in the first banning stage after processing: for some time (configuration parameter **ban-duration**), the plate is ignored regardless of its location in the frame. If the system sees this plate again in the first stage, the ban time is extended. After the first stage ends, the plate moves to the next one. In the second banning stage (configuration parameter **ban-duration-area**), the plate is ignored as long as it does not change its position in the frame. When the position changes (configuration parameter **ban-iou-threshold**), the plate will be processed and return to the first stage. After the second stage ends, the plate is removed from the ban list. If you do not want automatic plate banning to be applied, you must set the value of the **ban-duration** or **ban-duration-area** configuration parameter to zero, for example, 0s (0 seconds).

<a id="frs"></a>
## FRS
The system is designed for face recognition.

<a id="frs_used_dnn"></a>
### Neural Network Models Used
Currently, FRS uses three models:
- **scrfd** — designed for face detection in an image. [Link](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) to the project.
- **genet** — designed to determine the presence of a mask or sunglasses on the face. Based on [this](https://github.com/idstcv/GPU-Efficient-Networks) project. The model was obtained through transfer learning with fine-tuning on three classes: open face, face with a mask, face with sunglasses.
- **arcface** — designed to calculate the biometric face template. [Link](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch) to the project.

<a id="frs_scheme"></a>
### General Scheme of Interaction with FRS
The [API](https://rosteleset.github.io/falprs/), detailed description of which is in the repository in the **docs/openapi.yaml** file, is used to interact with the service. First, your backend registers video streams by calling the **addStream** API method. The main parameters of the method are:
- **streamId** — internal identifier for the backend (external for FRS) for the video stream;
- **url** — this is the URL for capturing a frame from the video stream. FRS does not decode video but works with individual frames (screenshots). For example, the URL might look like ***http://<hostname>/cgi-bin/images_cgi?channel=0&user=admin&pwd=<password>***
- **callback** — this is the URL that FRS will use when it recognizes a registered face. For example, ***http://<backend-address>/face_recognized?stream_id=1***

The **registerFace** method is used for face registration. Main parameters of the method:
- **streamId** — video stream identifier;
- **url** — this is the URL of the face image that needs to be registered. For example, ***http://<backend-address>/image_to_register.jpg***
Upon successful registration, the internal unique identifier of the registered face for FRS (external for the backend) — **faceId** — is returned.

The **motionDetection** method is used to start and end frame processing. The main idea is for FRS to process frames only when motion is detected in front of the video camera. Parameters of the method:
- **streamId** — video stream identifier;
- **start** — indicator of motion start or end. If **start=true**, FRS starts processing a frame from the video stream every second (set by the *delay-between-frames* parameter). If **start=false**, FRS stops processing.
- **duration** — optional, with **start=true** only: the period after which FRS stops processing by itself: a duration such as *30s* or *2m*, or a number of seconds. An invalid value is rejected with code 400. It replaces the *workflow-timeout* parameter of the video stream for this start; if it is left out or equals *0s*, *workflow-timeout* is used.

Besides POST, the method also accepts GET requests, for devices that can only send them. The parameters are then passed in the query string, with *start=t* or *start=f* and an optional *duration*, and the authorization token in the *token* parameter, for example: `http://localhost:9051/frs/api/motionDetection?streamId=1&start=t&token=<token>`. The other API methods accept POST requests only.

Frame processing implies the following chain of actions:
1. Face search using the *scrfd* neural network.
2. If faces are found, each is checked for "blur" and "frontality".
3. If the face is not blurred (clear image) and frontal, the presence of a mask and sunglasses is determined using the *genet* neural network.
4. For each face without a mask and without sunglasses, a biometric face template, also known as a descriptor, is calculated using the *arcface* neural network. Mathematically, the descriptor is a 512-dimensional vector.
5. Next, each such descriptor is compared pairwise with those registered in the system. Comparison is done by calculating the cosine of the angle between the descriptor vectors: the closer the value is to one, the more the face resembles the registered one. If the maximum cosine value is greater than the threshold value (*tolerance* parameter), the face is considered recognized and FRS calls the callback (face recognition event), providing the descriptor identifier (*faceId*) and the internal event identifier for FRS (external for the backend) (*eventId*) as parameters. If several recognized faces appear in one frame, the callback will be called for the "highest quality" ("best") face (*blur* parameter).
6. Each found non-blurred, frontal face, without a mask and without sunglasses, the best face is temporarily stored in the FRS log.

Using the **bestQuality** method, you can request the "best" frame from the FRS log. For example, a person unknown to the system approached the intercom and opened the door with a key. The backend knows the key opening time (date) and requests the best frame from FRS. FRS searches its log for the frame with the maximum *blur* from the time range [date - best-quality-interval-before; date + best-quality-interval-after] and returns it as a result. Such a frame is a good candidate for face registration using the **registerFace** method. As a rule, for good recognition, it is necessary to register several faces of one person, including from frames taken at night when the camera switches to infrared mode.

<a id="build_and_setup_falprs"></a>
## Project Build and Configuration
<a id="system_requirements"></a>
### System Requirements
* x86-64 CPU. Extended instruction sets (e.g. AVX2 and FMA) are not required: the service detects them at runtime and uses them where available.
* NVIDIA GPU with Compute Capability greater than or equal to 6.0 and 4 GB memory or more. Details can be found, for example, [here](https://developer.nvidia.com/cuda-gpus).
* Ubuntu 24.04 LTS or Ubuntu 26.04 LTS.
* PostgreSQL 16 or higher.

Git is needed to obtain the source code. If not installed, execute the command:
```bash
sudo apt-get install -y git
```
Obtaining the project source code:
```bash
cd ~
git clone https://github.com/rosteleset/falprs.git
```
<a id="install_drivers"></a>
### NVIDIA Driver Installation
If the latest NVIDIA drivers are already installed on the system, skip this step. You can use the **scripts/setup_nvidia_drivers.sh** script for installation. The main commands are taken from [here](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/index.html#ubuntu).
```bash
sudo ~/falprs/scripts/setup_nvidia_drivers.sh
```
After installation, the operating system must be rebooted:
```bash
sudo reboot
```

**Important:** turn off automatic package updates (*unattended-upgrades*) on the servers with the service. They can update the NVIDIA driver packages while the system runs and restart services, Triton Inference Server among them. The installed driver libraries then differ from the driver module loaded in the kernel, and the GPUs stop working (*nvidia-smi* reports *Failed to initialize NVML: Driver/library version mismatch*) until the system is rebooted. Turn the updates off and answer *No*:
```bash
sudo dpkg-reconfigure -plow unattended-upgrades
```
Check that `apt-config dump APT::Periodic::Unattended-Upgrade` now prints *"0"*. Update the system and the drivers by hand, at a time when the server may be rebooted. If you need to keep the automatic security updates, exclude at least the NVIDIA driver packages from them in the *Unattended-Upgrade::Package-Blacklist* section of the */etc/apt/apt.conf.d/50unattended-upgrades* file:
```
Unattended-Upgrade::Package-Blacklist {
    "nvidia-";
    "libnvidia-";
    "cuda-drivers";
};
```

<a id="install_de"></a>
### Docker Engine Installation
If Docker Engine is already installed on the system, skip this step. You can use the **scripts/setup_docker.sh** script for installation. The main commands are taken from [here](https://docs.docker.com/engine/install/ubuntu/#install-using-the-repository).
```bash
sudo ~/falprs/scripts/setup_docker.sh
```

<a id="install_ct"></a>
### NVIDIA Container Toolkit Installation
If NVIDIA Container Toolkit is already installed on the system, skip this step. You can use the **scripts/setup_nvidia_container_toolkit.sh** script for installation. The main commands are taken from [here](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
```bash
sudo ~/falprs/scripts/setup_nvidia_container_toolkit.sh
```
After installation, it is recommended to restart docker:
```bash
sudo systemctl restart docker
```

<a id="install_pg"></a>
### PostgreSQL Installation
If PostgreSQL is not installed, run the command:
```bash
sudo apt-get install -y postgresql
```

<a id="env_vars"></a>
### Environment Variables
Most repository scripts use environment variables. In the *scripts* directory, make a copy of the *.env.example* file and name it *.env*
Specify actual values for your system.
The major version of PostgreSQL is set by the **PG_VERSION** variable. You can find the installed PostgreSQL version with the command:
```bash
psql --version
psql (PostgreSQL) 16.14 (Ubuntu 16.14-0ubuntu0.24.04.1)
```
This means *PG_VERSION=16*
Other variables with the **PG_** prefix define the connection to PostgreSQL. Don't forget to specify your password. The build script writes the connections into the *config.toml* configuration only when it creates the file; later changes of these variables do not get into an existing configuration, so change the *dsn* settings in it as well. For a PostgreSQL cluster, list its servers in **PG_HOST_FRS** and **PG_HOST_LPRS** separated by commas (e.g. *PG_HOST_FRS=192.168.50.12,192.168.50.13*): the DB schemas are then updated on the master, whichever server it is, and the service connects to all of them.
The version of the Triton Inference Server container is set by the **TRITON_VERSION** variable. It is determined by the **Compute Capability** — the NVIDIA GPU hardware architecture version that determines the available instruction set, supported technologies (e.g., **Tensor cores**), and physical limitations of the GPU. It is needed for the **CUDA compiler** and software to understand how to efficiently execute code on the graphics card. You can find out the Compute Capability with the command:
```bash
nvidia-smi --query-gpu=compute_cap --format=csv
```
#### Compute Capability Support and Container Version Table
|Compute Capability|GPU Architecture|Container Version|
|--|--|--|
|< 6.0|Maxwell, Kepler, Fermi |Not supported|
|6.x|Pascal|24.04|
|7.0|Volta|24.09|
|>= 7.5|Turing, Ampere, Ada Lovelace, Blackwell, Hopper|The [latest](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver/tags)|

For example, the GPU GTX 1080 Ti has the Pascal architecture, so *TRITON_VERSION=24.04*

The project working directory is set by the **FALPRS_WORKDIR** variable (default value is */opt/falprs*).

The scripts build and install FALPRS. They install the Rust toolchain with *rustup* into the home directory of the user who runs them with *sudo*, if it is not installed yet.
**Important:** if you are migrating from an deprecated FRS project, you need to use the *sha1sum* utility to specify the hash sum of the ONNX file you used to create the TensorRT plan for the old *arcface* model. This value is specified in the **ARCFACE_SHA1** variable. For example, calculating the hash sum for the old *glint_r50.onnx* file:
```bash
sha1sum glint_r50.onnx
4fd7dce20b6987ba89910eda8614a33eb3593216  glint_r50.onnx
```
Then *ARCFACE_SHA1=4fd7dce20b6987ba89910eda8614a33eb3593216*

<a id="init_postgresql"></a>
### Initializing PostgreSQL
Use the **scripts/init_postgresql.sh** script:
```bash
sudo ~/falprs/scripts/init_postgresql.sh
```
The script creates databases, users, and assigns roles.

<a id="build_falprs"></a>
### Building the Project
Use the **scripts/build_falprs.sh** script:
```bash
sudo ~/falprs/scripts/build_falprs.sh
```

<a id="create_models"></a>
### Creating TensorRT Plans for Neural Network Models
TensorRT plans are used for inference, which can be obtained from neural network models in ONNX (Open Neural Network Exchange) format. To create plans in the working directory, use the **scripts/tensorrt_plans.sh** script:
```bash
sudo ~/falprs/scripts/tensorrt_plans.sh
```

<a id="config_falprs"></a>
### Project Configuration
To initially populate the databases, execute the commands:
```bash
~/falprs/scripts/sql_frs.sh
~/falprs/scripts/sql_lprs.sh
```
The project configuration is in the *config.toml* file in the working directory (by default **/opt/falprs**). The build script creates it from *config.toml.example*, which lists every setting with its default value and a description, and sets the database connections from the *.env* file. Later the file is not overwritten: neither the build nor the update script changes it, and new settings get their default values. Only the two database connections (*dsn* in the *[lprs.database]* and *[frs.database]* sections) are required; the other settings may be left out, and then their default values are used. Unknown settings are rejected: the service does not start and names the setting. To perform API methods with mandatory authorization, set *no-auth-group-id* to zero in the *[lprs]* and *[frs]* sections. Operation with a separate HTTP server is also possible. In this case, replace the values of the local paths and URL prefixes (*screenshots-path*, *screenshots-url-prefix* and the like) in the *[lprs]* and *[frs]* sections.

To send errors and Rust panics to GlitchTip, set `dsn` in the optional `[glitchtip]` section of the service config and restart FALPRS. Errors and critical failures are reported independently of local log levels. Each occurrence identifies the affected stream group and stream ID when available. Detailed frame logs stay local. Delivery uses a bounded background queue and reports can be lost during an outage.

To filter reports by cluster node, set `node-ip` in the same section to that node's IPv4 or IPv6 address. FALPRS then adds the `node_ip` tag to every report. Occurrences of the same error across nodes share one error group.

The video stream configs (the *config* member of **addStream**), the default video stream configs (**setStreamDefaultConfig**) and the FRS common config (**setCommonConfig**) are checked when they are set, against the parameter descriptions in *docs/openapi.yaml*: a value of another type, format or range is answered with code 400 naming the parameter, unknown parameters are dropped (the service writes a warning to its log), and a parameter set to *null* is removed, so that its default applies again. Numbers may also be given as strings and durations as a number of seconds; values are stored in their canonical form. A stored value the service cannot use is replaced with its default, with a warning in the log.

To start the container with **Triton Inference Server**, execute the command:
```bash
sudo ~/falprs/scripts/triton_service.sh
```
The script starts the container named *falprs-triton* with *--ipc=host*: the service then passes the detector inputs to Triton through system shared memory instead of sending them over the network, which takes less CPU. It is set in the *[inference]* section of *config.toml* and is on by default. With Triton on another host, or in a container started without *--ipc=host*, the service sends the inputs over gRPC and writes a warning to its log.
To create the **falprs** service and log rotation, execute the command:
```bash
sudo ~/falprs/scripts/falprs_service.sh
```
To start the **falprs** service, execute the command:
```bash
sudo systemctl start falprs.service
```

<a id="update_falprs"></a>
### Project Update
Before updating, make sure you have an up-to-date backup of the project's databases. Environment variables are loaded from the aforementioned *.env* file.

**Important:** if you are updating from an older version that did not use the *.env* file, first read the [Environment Variables](#env_vars) section. Set **TRITON_VERSION** according to the working version you are currently using.

**Important:** update the project with the **scripts/update_falprs.sh** script only. Older versions kept the configuration in the *config.yaml* file; the service no longer reads it, and the script converts it into *config.toml* during the update. If you update the service in another way, convert the configuration yourself before starting the service, otherwise it will not start:
```bash
cd /opt/falprs
sudo python3 ~/falprs/scripts/convert_config.py config.yaml config.toml
sudo mv config.yaml config.yaml.bak
```
and replace *config.yaml* with *config.toml* in the */etc/systemd/system/falprs.service* file.

**Important:** a Triton container started by an older *triton_service.sh* has no *--ipc=host*, so the service sends it the inputs over gRPC, with the warning *no shared memory for ...* in its log. Recreate the container once (the models are taken from the same place; *TRITON_VERSION* defaults to the version of the existing container):
```bash
sudo ~/falprs/scripts/triton_recreate.sh
```
The service registers its shared memory again on its own, at most an hour after Triton is back.

Update the repository and run the **scripts/update_falprs.sh** script:
```bash
cd ~/falprs
git pull
sudo ~/falprs/scripts/update_falprs.sh
```
The script:
* checks whether the installed FALPRS executable needs to be rebuilt and rebuilds it only if the installed version differs from the project version or cannot be determined
* converts the old *config.yaml* configuration into *config.toml* once, keeping your values, and keeps the old file as *config.yaml.bak*; settings that no longer exist are dropped, and the ones you had changed are listed in a warning. The service unit is switched to *config.toml*
* performs TensorRT planning before stopping any services and determines whether any TensorRT plans need to be regenerated
* downloads and checks the required neural network models and calculates their SHA1 hashes
* regenerates TensorRT plans only for changed models or missing plans
* removes the models that are no longer used from the Triton Inference Server model repository
* stops the `falprs` service and the Triton Inference Server container only when TensorRT plans need to be regenerated or unused models need to be removed
* starts the Triton Inference Server container again after successful TensorRT plan generation when it was running before the update
* updates schemas and data in the DB (old data is not overwritten); Triton Inference Server addresses with the HTTP port 8000, left from versions that used the Triton HTTP client, get the gRPC port 8001 in all the stored configs
* checks the video stream configs, default video stream configs and common configs stored in the DB and cleans them: values in a form the service also took (e.g. *"true"* or *"0.7"* as strings) are stored in their canonical form, so that the video streams keep working as before; FRS parameters stored in the wrong config of a stream group are moved to the right one; values the service ignored and unknown parameters are removed. The original configs of the changed rows are saved to the *config-cleanup-&lt;date&gt;.json* file in the working directory first
* restores the `falprs` service to its previous state after the update

If the FALPRS executable is up to date and all TensorRT plans are current, neither the `falprs` service nor the Triton Inference Server container is stopped during the update.

The update can also be run in phases, e.g. to update the servers of a cluster one at a time while a load balancer sends the requests to the other one. Each phase is a separate run of the script:
* `--build` builds the FALPRS executable and downloads the neural network models; the running services and the working directory are left as they are, and the TensorRT plans that the next phase will generate are listed
* `--install` is run on a server taken out of service: it converts the configuration, stops the `falprs` service if its executable has to be replaced and the Triton Inference Server container if TensorRT plans have to be generated, installs the executable, generates the plans and starts Triton Inference Server again; the `falprs` service is left stopped, and the DB is not touched
* `--finish` updates the DB and checks the stored configs as described above, and starts the `falprs` service
```bash
sudo ~/falprs/scripts/update_falprs.sh --build
sudo ~/falprs/scripts/update_falprs.sh --install
sudo ~/falprs/scripts/update_falprs.sh --finish
```
Updating the DB is the step after which servers with the previous version may no longer work correctly with it, so run `--finish` when the servers with the previous version no longer receive requests, or when the update does not change the DB in a way they cannot handle.

The stored configs can also be checked by hand. Without *--fix* the command only lists what would change and exits with code 1 if something needs cleaning:
```bash
cd /opt/falprs
sudo ./falprs -c config.toml check-configs
sudo ./falprs -c config.toml check-configs --fix
```

<a id="vstream_groups"></a>
### Managing Video Stream Groups
Each video stream belongs to one group. When populating with initial data, a group named *default* is automatically created. When calling API methods for this group, an authorization token can be omitted. To view, add, and remove groups, you can use the **utils/vstream_groups.py** script.

Install dependencies:
```bash
sudo apt-get install -y python3-psycopg2 python3-prettytable
```
Show the list of commands:
```bash
python3 ~/falprs/utils/vstream_groups.py -h
```
Example of adding a new group in FRS:
```bash
python3 ~/falprs/utils/vstream_groups.py -t frs -a "My new group"
```
Show the list of groups in FRS:
```bash
python3 ~/falprs/utils/vstream_groups.py -t frs -l
```
Example output:
```bash
+----------+--------------+--------------------------------------+
| id_group |  group_name  |              auth_token              |
+----------+--------------+--------------------------------------+
|    1     |   default    | 4b05cce8-d29e-4e7f-a1fa-247a91f3fd46 |
|    2     | My new group | 74c0e0f0-ea70-47fb-b715-8932baf7e049 |
+----------+--------------+--------------------------------------+
```
When calling API methods for new groups, an authorization token must be specified. If you want the authorization token to become mandatory for the default group, set the value to 0 for the *no-auth-group-id* settings in the *[lprs]* and *[frs]* sections of the project configuration file (*/opt/falprs/config.toml*) and restart the service.

<a id="examples"></a>
## Examples
Install dependencies:
```bash
sudo apt-get install -y nodejs npm libcairo2-dev libpango1.0-dev libjpeg-dev libgif-dev librsvg2-dev
```

<a id="lprs_examples"></a>
### LPRS
Go to the examples directory:
```bash
cd ~/falprs/examples/lprs
```
Install dependencies:
```bash
npm i
```
Start the test service for processing callbacks:
```bash
node lprs_backend.js
```
Add a "test" video stream. In a new console:
```bash
cd ~/falprs/examples/lprs
./test_add_stream.sh
```
Check that the stream is in the database:
```bash
./test_list_streams.sh | jq
```
The response should be a json file. Wait a minute for the new data to get into the FALPRS cache, then execute the command:
```bash
./test_workflow.sh
```
As a result of executing this command, in the console with the *lprs_backend.js* test service, we should see lines like:
```bash
[2024-10-16 12:37:16.108] Callback: {"streamId":"test001","date":"2024-10-16T09:37:16.103891056+00:00","eventId":1,"plates":["O588OA68"],"hasSpecial":false}
[2024-10-16 12:37:16.108] Matched numbers: O588OA68
[2024-10-16 12:37:16.162] Save image to file: /tmp/lprs_backend/screenshots/49b507ac-9b7d-43a6-94f0-18f647fc1f5c.jpg
```
And in the */tmp/lprs_backend/screenshots* directory, an image file should appear:
![](./examples/lprs/test001_draw.jpg)

Delete the "test" video stream:
```bash
./test_remove_stream.sh
```
Go to the console from which the test service for processing callbacks was launched and stop it.

<a id="frs_examples"></a>
### FRS
Go to the examples directory:
```bash
cd ~/falprs/examples/frs
```
Install dependencies:
```bash
npm i
```
Start the test service for processing callbacks:
```bash
node frs_backend.js
```
Add a "test" video stream. In a new console:
```bash
cd ~/falprs/examples/frs
./test_add_stream.sh
```
Check that the stream is in the database:
```bash
./test_list_streams.sh | jq
```
The response should be a json file. Wait 10 seconds for the new data to get into the FALPRS cache, then execute the face registration command:
```bash
./test_register_face.sh
```
Check that the face is in the database:
```bash
./test_list_all_faces.sh | jq
```
The response should be a json file. Wait 10 seconds for the new data to get into the FALPRS cache, then execute the command:
```bash
./test_workflow.sh
```
As a result of executing this command, in the console with the *frs_backend.js* test service, we should see lines like:
```bash
[2024-10-21 15:34:29.180] Callback: {"faceId":1,"eventId":1}
[2024-10-21 15:34:29.180] This is Albert Einstein
[2024-10-21 15:34:29.220] Save image to file: /tmp/frs_backend/screenshots/492d7722d038434d9e2676648991e65e.jpg
```
And in the */tmp/frs_backend/screenshots* directory, an image file should appear:
![](./examples/frs/einstein_001_draw.jpg)

Delete the "test" video stream:
```bash
./test_remove_stream.sh
```
Go to the console from which the test service for processing callbacks was launched and stop it.


<a id="tests"></a>
## Tests
Install dependencies:
```bash
sudo apt-get install -y python3-requests python3-pytest python3-pytest-order python3-pil
```
Create directories and test databases:
```bash
cd ~/falprs/tests
./test_prepare.sh
```
The tests start `target/release/falprs` with `tests/test_config.toml`. Set `FALPRS_BIN` to test a different build.

<a id="lprs_tests"></a>
### LPRS
```bash
pytest -v -s test_api_lprs.py
pytest -v -s test_api_lprs_callbacks.py
```

<a id="frs_tests"></a>
### FRS
```bash
pytest -v -s test_api_frs.py
pytest -v -s test_api_frs_callbacks.py
```

<a id="service_tests"></a>
### Service Endpoints
```bash
pytest -v -s test_service_endpoints.py
```
After finishing the tests, delete the directories and test databases:
```bash
./test_clean.sh
```

<a id="rust_unit_tests"></a>
### Rust Unit Tests
The unit tests need neither the test databases nor Triton Inference Server:
```bash
cd ~/falprs
cargo test
```
The tests of the *config.yaml* converter, which also need the *python3-yaml* package:
```bash
sudo apt-get install -y python3-yaml
python3 -m pytest ~/falprs/scripts/tests
```

<a id="stress_tests"></a>
### Stress Tests
The *tests/stress* directory holds the stress tests of FRS and LPRS: a throughput and load comparison over *pipelines-per-cpu* values (**sweep**) and a long run of both subsystems that fails on memory, file descriptor or thread leaks, screenshot directories that keep growing and errors in the logs (**soak**). The runner prepares the test databases and starts the service itself, so do not run it together with the tests above. It also accepts `FALPRS_BIN`. Install dependencies:
```bash
sudo apt-get install -y python3-aiohttp
```
Examples:
```bash
python3 ~/falprs/tests/stress/stress.py sweep
python3 ~/falprs/tests/stress/stress.py soak
```
The runner stops the service at the end, also when it is interrupted, but leaves the test databases and the */tmp/test_falprs* directory; the next run, like *test_prepare.sh*, recreates them. After finishing the stress tests, delete them:
```bash
~/falprs/tests/test_clean.sh
```
The modes, arguments, results and failure criteria are described in [tests/stress/README.md](./tests/stress/README.md).

<a id="frs_sync_data"></a>
### Data Synchronization with the Deprecated FRS Project
The *sync_data.py* script from the *utils* directory of this repository does a full synchronization: it deletes unnecessary records and adds missing ones in the new database. Before running the script, make sure that your old service is stopped, and the new one is correctly configured and also stopped. Install dependencies:
```bash
sudo apt-get install -y pip python3-virtualenv
```
Go to the directory with the script:
```bash
cd ~/falprs/utils
```
Copy the file:
```bash
cp config.sample.py config.py
```
In the *config.py* file, replace the variable values in accordance with your configuration of the old and new services. Variables of the type *mysql_** and *\*_old* refer to the old project, *pg_** and *\*_new* — to the new one. Execute the commands:
```bash
virtualenv venv
source venv/bin/activate
pip install -r requirements.txt
python3 sync_data.py
```
After the script runs, a success message should appear.
Delete the virtual environment:
```bash
deactivate
rm -rf ./__pycache__/
rm -rf venv
```

<a id="cpu_gpu_load"></a>
### Examples of CPU and GPU Load Charts
Below are load data for a cluster of two unequal servers with different shares of video stream processing. In this case, these are intercom cameras installed in apartment buildings, and processing is carried out in accordance with motion detection.

#### First Server
![](./docs/srv1_cpu.png)
![](./docs/srv1_gpu.png)

#### Second Server
![](./docs/srv2_cpu.png)
![](./docs/srv2_gpu.png)
