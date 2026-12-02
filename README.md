# A2 student : test sur le vrai robot depuis un portable

La policy LiDAR (`models/a2_student_ft6_6700.pt`) tourne sur **ce portable**. Le portable est branché en Ethernet sur l'A2 et utilise le SDK officiel Unitree (`unitree_sdk2py`). **Rien n'est lancé sur le robot.** Tout ce que le robot publie est enregistré.

Ce dossier est autonome : environnement uv, modèle et code. Le code est copié tel quel depuis le dépôt d'entraînement (Romulus-Adopt-AI) ; `scripts/check.py` vérifie qu'il donne exactement la même grille LiDAR et les mêmes actions que lui.

## 1. Installation (une fois, avec internet)

Il faut macOS ou Linux, et [uv](https://docs.astral.sh/uv/) :

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # si uv n'est pas installé
cd a2_student_deploy
uv sync                                                 # Python 3.12, torch, SDK Unitree (~2-3 Go, quelques minutes)
uv run python scripts/check.py                          # doit finir par ALL OK
```

## 2. Sur place, dans l'ordre

**a. Allumer** le robot et la télécommande Unitree, comme d'habitude.

**b. Câble** entre le port **Ethernet 1** du robot (switch PC1) et le portable (adaptateur USB-C → Ethernet).

**c. Nom de l'adaptateur Ethernet** : il apparaît quand on branche l'adaptateur (souvent `en5`, `en7` ou `en8` sur Mac, `enp…` ou `eth0` sur Linux).

```bash
ifconfig          # macOS     (Linux : ip -br addr)
```

**d. Adresse du portable sur le réseau du robot** (remplacer `en7`) :

```bash
sudo ifconfig en7 inet 192.168.123.222 netmask 255.255.255.0        # macOS
# Linux : sudo ip addr add 192.168.123.222/24 dev eth0 && sudo ip link set eth0 up
ping -c 3 192.168.123.161                                            # doit répondre
```

**e. Découverte, lecture seule (~30 s)**. Poser une boîte d'au moins 20 cm à ~1 m **devant** le robot :

```bash
uv run python scripts/discover.py --iface en7 --box-ahead
```

Pendant qu'il tourne, **bouger les sticks de la télécommande** et **une patte à la main**. À la fin, vérifier :
- `motors: OK` ;
- `remote: active` ;
- les LiDAR avant et arrière ;
- **la ligne `next:`**, à copier pour la suite.

Le rapport est enregistré dans `outputs/real/discover/<date>/report.txt`.

**f. Essai à vide** : la ligne `next:` contient déjà `--dry-run`.

```bash
uv run python scripts/run_a2.py --iface en7 --front <topic> --rear <topic> --dry-run
```

Le contrôleur Unitree pilote : faire marcher le robot avec la télécommande pendant 1–2 min. La policy calcule ses actions sans rien envoyer, et tout est enregistré. Quitter avec `q` puis Entrée.

**g. La policy pilote** (zone dégagée, robot suspendu si possible, quelqu'un à côté).
1. Télécommande : **L2+A** pour coucher le robot.
2. Même commande **sans `--dry-run`**, vitesses réduites :
   ```bash
   uv run python scripts/run_a2.py --iface en7 --front <topic> --rear <topic> --vx-max 0.3 --vy-max 0.2 --wz-max 0.4
   ```
3. Terminal : `s` puis Entrée. Le contrôleur Unitree est désactivé et le robot se relève (4 s).
4. Télécommande :

| Télécommande | Action |
|---|---|
| **R2 + A** | la policy prend la main |
| stick gauche haut/bas | avancer / reculer |
| stick gauche gauche/droite | pas de côté |
| stick droit gauche/droite | tourner |
| **L2 + B** | **arrêt d'urgence** : le robot s'affaisse doucement |
| **L2 + Haut** | se relever |

5. Fin : `q` puis Entrée (ou Ctrl-C). Le robot s'affaisse et la session est sauvegardée.

**h. Après** : **redémarrer le robot** pour retrouver le contrôleur Unitree.

## 3. Les données

Une session = un dossier `recordings/<date>/`.

```bash
uv run python scripts/inspect_recording.py recordings/<date>            # résumé
uv run python scripts/inspect_recording.py recordings/<date> --export   # -> npz / jpg / npy
```

Contenu :
- état moteurs + IMU à 500 Hz : position, vitesse, couple, température, tension, erreurs, télécommande ;
- tous les ordres moteurs ;
- l'estimation d'état Unitree, si publiée ;
- chaque nuage LiDAR brut ;
- les caméras, si les services vidéo répondent ;
- à chaque pas de la policy : observation, action, grille de voxels, vitesse estimée.

⚠️ Les nuages bruts prennent ~1–2 Go par minute et par LiDAR : prévoir de la place, ou ajouter `--lidar-record off`.

Pour enregistrer sans policy (le contrôleur Unitree pilote) :

```bash
uv run python scripts/record.py --iface en7
```

## Si ça coince

| Symptôme | Que faire |
|---|---|
| pas de réponse au ping | mauvais port du robot ou mauvais nom d'adaptateur |
| `discover` : pas de `rt/lowstate` | le portable n'est pas sur le réseau 192.168.123.x du robot |
| `discover` : aucun nuage LiDAR | les LiDAR ne sont pas visibles depuis le portable : envoyer `report.txt` |
| `remote: silent` | piloter avec une vitesse fixe `--cmd 0.2 0 0`, arrêter avec `d` + Entrée |
| front / rear `UNKNOWN` | relancer `discover` avec la boîte bien au milieu, à ~1 m devant |

Tester sans robot (faux A2 sur la machine) :

```bash
uv run python scripts/mock_robot.py --iface lo0 &        # Linux : --iface lo
uv run python scripts/discover.py --iface lo0
```

## Contenu

| | |
|---|---|
| `models/` | la policy (`.pt` torch, `.onnx`) et sa fiche |
| `src/a2deploy/` | `a2.py` (constantes A2, CRC, DDS), `control.py` (robot, observation, policy), `lidar.py` + `grid.py` + `deploy.py` (nuage → voxels), `policy.py` (réseau), `recorder.py`, `sensors.py` (processus d'enregistrement) |
| `scripts/` | `check.py`, `discover.py`, `run_a2.py`, `record.py`, `inspect_recording.py`, `mock_robot.py` |
| `tests/reference.npz` | grille et actions calculées par le dépôt d'entraînement, pour `check.py` |
