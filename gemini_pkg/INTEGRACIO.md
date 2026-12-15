# Gemini Speech-to-Search: a hallgatói kód integrálása az F1TENTH autóba

Ez a leírás azt foglalja össze, hogyan lett az önálló, laptopon futó hallgatói
prototípusból (`AutonomousCar/`) ROS 2 node az F1TENTH autó rendszerében
(`f1tenth_system/gemini_pkg/`). Alapanyagnak szántuk a dolgozat megfelelő
fejezetéhez.

---

## 1. Kiindulópont: a hallgatói prototípus (`AutonomousCar/`)

A prototípus egyetlen Python program (`main.py`), ami laptopon, webkamerával fut:

| Modul | Feladat |
|---|---|
| `AI/speech.py` – `listen()` | Mikrofonfelvétel a `speech_recognition` könyvtárral, majd **Google Speech-to-Text** (`hu-HU`) → szöveges parancs |
| `AI/gemini_api.py` – `interpret_command()` | A szöveges parancsot Gemini (`gemini-3.1-flash-lite`) alakítja `VehicleCommand` objektummá (JSON schema: `target`, `action`, `distance_cm`). A `target` egy angol YOLO (COCO) osztálynév, pl. „szék” → `chair` |
| `AI/command_parser.py` | A `VehicleCommand` Pydantic modell |
| `perception/yolo_detector.py` – `YOLODetector` | YOLO (`yolo26s.pt`, `conf=0.5`), **csak a keresett osztályra** futtatva (`classes=[id]`), a legnagyobb konfidenciájú találatot adja vissza (bbox, középpont) |
| `control/navigation.py` – `SearchNavigation` | Keresőmozgás: 2 s-onként váltakozó `LEFT_FORWARD` / `RIGHT_BACKWARD` fázis; a kimenet egy dict, `speed` és `steering` −1…+1 közötti **normalizált** érték |
| `main.py` | Főciklus: `cv2.VideoCapture(0)` kép → YOLO → ha van találat: `stop()`, ha nincs: `get_command()`; a parancsot csak **kiírja** a konzolra, a képet `cv2.imshow()`-val mutatja |

A prototípus tehát a teljes logikát tartalmazta (hang → cél → keresés → megállás),
de a kiszámolt parancsok nem jutottak el semmilyen aktuátorhoz.

---

## 2. Mit mivé alakítottunk – összefoglaló táblázat

| Hallgatói prototípus | Integrált változat (`gemini_pkg`) | Miért |
|---|---|---|
| `main.py` `while True` ciklus | `SpeechToSearch` ROS 2 node (`speech_to_search_node.py`), 30 Hz-es timer callback (`camera_callback`) | ROS-ban node-ként kell futnia, a többi node-dal topicokon kommunikál |
| `speech_recognition` + Google STT → szöveg → Gemini szövegértelmezés (2 lépés) | A felvett **WAV hangfájlt közvetlenül Geminihez** küldjük (multimodális bemenet), ami egy lépésben adja vissza a YOLO osztálynevet | Egy hálózati hívással kevesebb, kevesebb függőség; a Gemini magyar és angol beszédet is ért |
| Laptop mikrofon (`sr.Microphone()`, csendig hallgat) | Logitech C270 webkamera mikrofonja, fix **3 s** felvétel (`webcam_audio_rec.py`, `sounddevice`, 48 kHz, mono, int16) | Az autón ez a mikrofon van; a fix hossz kiszámítható, zajos környezetben is leáll |
| `VehicleCommand` (`target`, `action`, `distance_cm`) | Csak a cél osztálynév: `{"target": "<class name>"}` | A keresés + megközelítés egy rögzített folyamat, az `action`-t nem használjuk; a megállási távolság paraméter (`stop_distance`) |
| A prompt példákban felsorolt COCO nevek | A prompt megkapja a **betöltött YOLO modell összes osztálynevét** (`self.model.names`), és a választ a szerver **validálja** (ha nincs a listában → `"none"`) | Gemini csak olyan osztályt adhat vissza, amit a YOLO tényleg ismer |
| `cv2.VideoCapture(0)` webkamera | **Intel RealSense D435i**, `pyrealsense2`, színes + mélységkép 848×480 @ 30 FPS, a mélység a színes képhez igazítva (`rs.align`) | Az autó kamerája; a mélység a cél 3D pozíciójához kell |
| `YOLODetector.detect()` | Ugyanaz a logika a node-ban: `self.model(color_image, classes=[target_class_id], conf=0.5)`, legjobb konfidenciájú box | A hallgatói detektálási logika változatlan maradt |
| Megállás **bármilyen** találatra | Megállás csak akkor, ha a bbox középpontja a kép **vízszintes közepén** van (± `center_tolerance` = a képszélesség 15%-a) | Így az autó a tárgy felé néz, amikor megáll – ez a megközelítés feltétele |
| `SearchNavigation` dict, normalizált −1…+1 | `search_command()` → **m/s és radián**, `AckermannDriveStamped` üzenet a `/drive` topicra | Az F1TENTH stack Ackermann parancsokat vár fizikai egységekben |
| Fázisok: `LEFT_FORWARD` / `RIGHT_BACKWARD` | `BACKWARD` (+0,3 rad kormány) / `FORWARD` (−0,3 rad), 0,5 m/s, 2 s-onként váltva, **hátrafelé indul** | Ugyanaz az előre-hátra „tolatgatós” forduló mozgás; hátrafelé kezdve nem megy neki az előtte lévő dolgoknak |
| – | **Indító „kick”**: fázisváltáskor 1,0 m/s-mal indul, amíg az odometria (`/odom`) szerint el nem éri a keresési sebesség felét (max. 0,5 s) | Álló helyzetből a motor 0,5 m/s paranccsal nem mindig indul el |
| – | **CSRT tracker** (`cv2.legacy.TrackerCSRT_create`) a megtalált tárgyra | A YOLO-t nem kell tovább futtatni, a tracker gyorsabb és a tárgyat folyamatosan követi |
| – | **Megközelítés** pure pursuit-tal (`cone_pkg`), RealSense mélységből számolt 3D célponttal | Új funkció: a tárgyhoz oda is megy |
| `cv2.imshow()` ablak | **MJPEG stream böngészőbe** (`http://<autó-ip>:8080/`) + állapotsor a képen; opcionálisan ROS képtopic (`/search/detection/image`) | Az autón nincs monitor; menet közben laptopról/telefonról nézhető |
| `input()` / ESC billentyű | **Logitech F710 joystick** gombok (lásd 6. fejezet) | Az autót távolról kezeljük, és kell biztonsági (deadman) gomb |
| `.env` a projekt gyökerében | `gemini_pkg/gemini_pkg/.env` (`GEMINI_API_KEY`), gitignore-olva | Ugyanaz, csak a csomagon belül |

---

## 3. Architektúra: miért két folyamat?

Az autón **ROS 2 Foxy** fut, ami **Python 3.8**-hoz kötött, a hallgató által használt
`google-genai` könyvtárhoz viszont **Python ≥ 3.10** kell. Ezért a rendszert két
folyamatra bontottuk („wrapper” megoldás):

| Folyamat | Python | Fájl | Feladat |
|---|---|---|---|
| **Gemini szerver** | 3.12, külön venv (`gemini_pkg/.venv`, `uv`-vel létrehozva) | `gemini_server.py` + `gemini_agent.py` | FastAPI + uvicorn HTTP szerver a `127.0.0.1:8000` címen; ez hívja a Gemini API-t |
| **ROS node** | 3.8, a rendszer Pythonja | `speech_to_search_node.py` | Hangfelvétel, kamera, YOLO, tracker, vezérlés, joystick; HTTP-n kérdezi a szervert |

A kettő között egyetlen HTTP végpont van:

```
POST http://127.0.0.1:8000/audio_to_class
Kérés:  {"audio_path": "temp_audio.wav", "class_names": ["person", "bicycle", ..., "toothbrush"]}
Válasz: {"target_class": "cell phone"}      // vagy "none"
```

A hangot nem küldjük át a kérésben: a node a WAV fájlt a csomag mappájába menti, a
szerver ugyanonnan olvassa be (mindkét folyamat ugyanazon a gépen, ugyanabban a
konténerben fut). A szervert a launch fájl indítja (`ExecuteProcess`, a venv
Pythonjával), így egy paranccsal elindul minden.

### A Gemini prompt (`gemini_agent.py`, `get_target_class_from_audio`)

- modell: `gemini-3.1-flash-lite` (ugyanaz, mint a prototípusban),
- bemenet: prompt + a WAV fájl (`types.Part.from_bytes(..., mime_type='audio/wav')`),
- a prompt megmondja, hogy a hang lehet magyar vagy angol, a választ pontosan egy
  YOLO osztálynévként kell adni (példák: „telefon” / „mobile phone” → `cell phone`,
  „palack” → `bottle`, „szék” → `chair`), ha egyik sem illik: `none`,
- kimenet: JSON (`response_mime_type="application/json"`), `{"target": "..."}`,
- a szerver ellenőrzi, hogy a válasz benne van-e a kapott osztálylistában.

---

## 4. A rendszer felépítése (ROS topicok)

```mermaid
flowchart LR
    MIC[C270 mikrofon] -->|3 s WAV| NODE
    NODE -->|HTTP POST /audio_to_class| SRV[Gemini szerver<br/>FastAPI, Py 3.12]
    SRV -->|Gemini API| G[(Google Gemini)]
    SRV -->|target_class| NODE
    RS[RealSense D435i<br/>szín + mélység] --> NODE[speech_to_search_node]
    JOY[F710 joystick] --> JN[joy_node] -->|/joy| NODE
    JN --> JT[joy_teleop]
    JT -->|/autonomous_enable<br/>X gomb| NODE
    JT -->|/autonomous_enable| PP
    JT -->|/teleop<br/>kézi vezetés| MUX
    NODE -->|/target_point| PP[pure_pursuit_control<br/>cone_pkg]
    PP -->|/approach/drive| NODE
    VESC_ODOM[vesc_to_odom] -->|/odom| NODE
    NODE -->|/drive| MUX[ackermann_mux]
    MUX -->|/ackermann_drive| A2V[ackermann_to_vesc] --> VD[vesc_driver] --> M[Motor + szervó]
    NODE -->|MJPEG :8080| WEB[Böngésző]
```

### Topicok, amiket a node használ

| Topic | Típus | Irány | Mire |
|---|---|---|---|
| `/joy` | `sensor_msgs/Joy` | be | gombok (Start, Back, RB), és a joystick „élő-e” figyelése |
| `/autonomous_enable` | `std_msgs/Bool` | be | X gomb nyomva tartva = mozoghat (deadman) |
| `/odom` | `nav_msgs/Odometry` | be | tényleges sebesség a kick-hez |
| `/approach/drive` | `ackermann_msgs/AckermannDriveStamped` | be | a pure pursuit kimenete megközelítéskor |
| `/drive` | `ackermann_msgs/AckermannDriveStamped` | ki | **az egyetlen** vezetési parancs az autó felé |
| `/target_point` | `geometry_msgs/Point` | ki | a tárgy helye az autó koordináta-rendszerében a pure pursuitnak |
| `/search/detection/image` | `sensor_msgs/Image` | ki | annotált kép (csak ha `publish_img:=true`), 424×240 |

---

## 5. Hogyan jut el a jel a motorig

1. A node minden ciklusban (30 Hz) kiszámolja a sebességet [m/s] és a kormányszöget
   [rad], és `AckermannDriveStamped` üzenetként kiküldi a **`/drive`** topicra
   (`publish_drive()`).
2. **Biztonsági kapu** a `publish_drive()`-ban: ha az X nincs nyomva tartva
   (`/autonomous_enable` hamis), vagy 0,5 s óta nem jött `/joy` üzenet (pl. a
   joystick elvesztette a kapcsolatot), akkor sebesség = 0, kormány = 0 megy ki.
3. Az **`ackermann_mux`** két bemenetet kezel (`f1tenth_stack/config/mux.yaml`):
   - `drive` (autonóm), prioritás 10, timeout 0,2 s,
   - `teleop` (kézi joystick), prioritás 100, timeout 0,2 s.

   Ha a kézi vezetés aktív, felülírja az autonómot. A kimenet az `ackermann_drive`.
4. Az **`ackermann_to_vesc_node`** a m/s-ot motorfordulatra (ERPM), a radiánt
   szervó pozícióra alakítja (`vesc.yaml` erősítései alapján).
5. A **`vesc_driver_node`** soros porton elküldi a VESC motorvezérlőnek.
6. A **`vesc_to_odom_node`** a VESC visszajelzéséből `/odom`-ot számol, amit a
   node a kick-hez használ.

### Csak egy node vezet

A pure pursuit (`cone_pkg/pure_pursuit_control`) is `/drive`-ra publikálna. Hogy a
keresőmozgás és a pure pursuit ne „verekedjen”, a launch fájlban a pure pursuit
kimenetét átirányítottuk (remap) `/approach/drive`-ra. A node ezt csak
**megközelítés közben** továbbítja `/drive`-ra (`forward_approach_drive()`), és
ha a legutóbbi pure pursuit parancs 0,2 s-nál régebbi, inkább megáll.

---

## 6. Gombok (Logitech F710)

| Gomb | Index | Funkció |
|---|---|---|
| **Start** | `buttons[7]` | Hangparancs indítása: 3 s felvétel → Gemini → keresés indul |
| **X** (nyomva tartva) | `buttons[2]` → `joy_teleop` → `/autonomous_enable` | **Deadman**: az autó csak addig mozog, amíg nyomva van. Elengedve azonnal megáll |
| **RB** (nyomva tartva, X-szel együtt) | `buttons[5]` (`approach_button` paraméter) | Követés közben: a tárgy megközelítése |
| **Back** | `buttons[6]` | Keresés / követés leállítása, vissza IDLE állapotba |
| **D-pad fel / le** | `axes[7]` | A pure pursuit sebességszorzója (0,5-ös lépésekben, alap 2 m/s) – a megközelítés sebessége |
| **A** (nyomva tartva) + jobb kar függőleges / bal kar vízszintes | `buttons[0]`, `axes[4]`, `axes[0]` | Kézi vezetés (`/teleop`), mindig felülírja az autonóm módot |

---

## 7. Állapotgép és működés lépésről lépésre

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> IDLE: Start → felvétel + Gemini<br/>(háttérszálon)
    IDLE --> SEARCHING: érvényes YOLO osztály jött
    SEARCHING --> TRACKING: tárgy a kép közepén
    TRACKING --> IDLE: tracker elvesztette
    SEARCHING --> IDLE: Back
    TRACKING --> IDLE: Back
```

### IDLE
- Az autó áll (0 sebesség megy ki), a stream a kamera képét mutatja.
- **Start** megnyomására egy háttérszál (`ThreadPoolExecutor`, hogy a 30 Hz-es
  kamera ciklus ne akadjon meg) elindítja a `run_speech_to_class()`-t:
  1. „Listening...” – 3 s hangfelvétel a C270 mikrofonjáról → `temp_audio.wav`,
  2. „Processing voice command...” – HTTP kérés a Gemini szervernek a hangfájllal és
     a YOLO osztálynevekkel,
  3. ha a válasz érvényes osztálynév → `SEARCHING`; ha `none` → hibaüzenet a képen,
     újra lehet próbálni.
- Egy `busy` jelző megakadályozza, hogy a Start többszöri nyomása több felvételt indítson.

### SEARCHING (a hallgató logikája)
- Minden képkockán YOLO fut, **csak a keresett osztályra**, `conf=0.5`.
- Ha nincs találat, vagy a legjobb találat nincs a kép közepén → keresőmozgás:
  - `BACKWARD`: −0,5 m/s, +0,3 rad (kormány az egyik irányba),
  - `FORWARD`: +0,5 m/s, −0,3 rad (kormány a másik irányba),
  - 2 s-onként váltás, minden váltáskor és az X újbóli lenyomásakor „kick”.

  Ez a hallgató `SearchNavigation` osztályának mozgása: az autó helyben
  forgolódik, mint egy többlépéses parkolási fordulóban, így körbenéz.
- Ha a bbox középpontja a középső sávban van (a stream-en a két sárga függőleges
  vonal között) → megállás, a CSRT tracker inicializálása a YOLO bboxszal →
  `TRACKING`.

### TRACKING + megközelítés (új rész)
- A YOLO helyett a CSRT tracker követi a tárgyat (zöld keret a képen).
- Csak ilyenkor igazítjuk a mélységképet a színes képhez (`rs.align`), mert ez drága.
- **RB nélkül** az autó áll, a képen: „Tracking: …, hold RB to approach”.
- **RB + X** nyomva tartva:
  1. **Pixelből 3D pont** (`bbox_to_world()`): a bbox közepén egy kis ablak
     (a bbox méretének ~1/4-e) érvényes mélységértékeinek **mediánja** (egyetlen pixel
     gyakran 0, azaz nincs mélységadat), majd `rs2_deproject_pixel_to_point()` a
     kamera belső paramétereivel.
  2. **Koordináta-transzformáció**: kamera (x jobbra, y le, z előre) → autó
     (x előre, y balra, z fel): `(z, −x + 0,037, −y)`. A 0,037 m a színes kamera
     oldalirányú eltolása a RealSense közepéhez képest.
  3. Ha a tárgy távolsága > `stop_distance` (0,7 m): `/target_point`-ra küldjük
     (`x`, `y` = pont, `z` = távolság, amit a pure pursuit look-ahead távolságként
     használ), és a pure pursuit `/approach/drive` parancsát továbbítjuk `/drive`-ra.
  4. A **pure pursuit** a célpont szögéből számol kormányszöget:
     `α = atan2(y, x)`, `κ = 2·sin(α) / L`, `δ = atan(tengelytáv · κ)`,
     tengelytáv = 0,33 m, `L` = a cél távolsága.
  5. Ha a távolság < 0,7 m → megáll („Reached …”).
- Megáll akkor is, ha az RB-t vagy az X-et elengedjük, ha nincs mélységadat, vagy ha
  a tracker elveszti a tárgyat (ekkor `IDLE`, újra Start).

---

## 8. Kamera stream és visszajelzés

- `mjpeg_streamer.py`: egyszerű HTTP szerver (`ThreadingHTTPServer`) a 8080-as
  porton, `multipart/x-mixed-replace` MJPEG formátumban; böngészőben:
  `http://<autó-ip>:8080/`.
- Képkockánként 424×240-re kicsinyít, JPEG 60% minőség; `TCP_NODELAY` és kis
  küldési puffer, hogy lassú Wi-Fi-n se gyűljenek fel a régi képek (alacsony késleltetés).
- A kép tetején fekete sávban az aktuális állapot: „Press Start…”, „Listening...”,
  „Processing voice command...”, „Searching for: …”, „Tracking: …”,
  „Approaching …: 1.8 m”, „Reached …”, „Lost …”.
- Keresés közben a YOLO boxok és a középső sáv határai (sárga vonalak) is látszanak.

---

## 9. Indítás

```bash
# egyszer konténer-indítás után (venv, függőségek, ellenőrzés)
bash /workspace/src/f1tenth_system/gemini_pkg/setup_env.sh
colcon build && source install/setup.bash

# minden egy paranccsal (Gemini szerver is)
ros2 launch f1tenth_stack gemini_search_launch.py
```

A `gemini_search_launch.py` indítja: `joy_node`, `joy_teleop`, `vesc_driver_node`,
`ackermann_to_vesc_node`, `vesc_to_odom_node`, `ackermann_mux`,
`pure_pursuit_control` (remap: `/drive` → `/approach/drive`), a Gemini szervert
(`ExecuteProcess`, venv Python) és a `speech_to_search_node`-ot.

### A node paraméterei

| Paraméter | Alapérték | Jelentés |
|---|---|---|
| `model_path` | `gemini_pkg/yolo26s.pt` | YOLO modell (ugyanaz, mint a prototípusban) |
| `conf` | 0,5 | YOLO konfidencia küszöb |
| `search_speed` | 0,5 m/s | keresési sebesség |
| `search_steering` | 0,3 rad | keresési kormányszög |
| `phase_duration` | 2,0 s | előre/hátra fázis hossza |
| `kick_speed` | 1,0 m/s | indító sebesség |
| `kick_max_duration` | 0,5 s | a kick maximális ideje |
| `kick_until` | 0,5 | a kick addig tart, amíg el nem éri a `search_speed` ennyiszeresét |
| `center_tolerance` | 0,15 | középső sáv fél szélessége a képszélesség arányában |
| `approach_button` | 5 (RB) | megközelítés gomb indexe |
| `stop_distance` | 0,7 m | ilyen közel áll meg a tárgytól |
| `publish_img` | false | annotált kép ROS topicon |
| `stream` / `stream_port` | true / 8080 | böngészős kamera stream |

---

## 10. Röviden a dolgozatba: mi maradt meg a hallgató munkájából

- A **koncepció és a folyamat**: hangparancs → Gemini → YOLO osztálynév → keresőmozgás
  → megállás, ha megvan a tárgy.
- A **Gemini-alapú parancsértelmezés** ötlete és a prompt felépítése (magyar → angol
  COCO osztálynév, példákkal, JSON kimenettel), ugyanazzal a modellel.
- A **YOLO detektálás** módja (`yolo26s.pt`, csak a cél osztályra szűrve, legjobb
  konfidencia, 0,5-ös küszöb).
- A **keresőmozgás** (váltakozó előre/hátra fázis ellentétes kormányzással, 2 s).

Amit az integráció hozzátett: ROS 2 node-dá alakítás, két folyamatos (Python 3.8 /
3.12) architektúra HTTP-n keresztül, közvetlen hang → Gemini feldolgozás, RealSense
kamera mélységgel, fizikai egységek és Ackermann üzenetek, mux-on át a VESC-ig,
deadman és joystick-kezelés, középre igazított megállás, indító kick, CSRT követés,
3D célpont és pure pursuit megközelítés, böngészős stream.
