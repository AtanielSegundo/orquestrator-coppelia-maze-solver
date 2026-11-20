import argparse

from src.definitions import SIM

from runner.constants import KART_HOST, KART_PORT, CONTROLS, HELP


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="coppelia_main.py",
        epilog=CONTROLS + HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-m", "--maze", default=SIM.DEFAULT_MAZE,
                   help="arquivo .maze (ou so o nome, ex: big_eg)")
    p.add_argument("--cell-lenght", type=float, default=0.3,
                   help="lado real da celula em metros (default: %(default)s)")
    p.add_argument("--kart-lenght", type=float, default=0.28,
                   help="maior lado do kart em metros (default: %(default)s)")
    p.add_argument("--host", default=KART_HOST,
                   help="IP do Lafvin PiKart (default: %(default)s)")
    p.add_argument("--port", type=int, default=KART_PORT,
                   help="porta do web.py do kart (default: %(default)s)")
    p.add_argument("--turn-speed", type=float, default=0.2,
                   help="'speed' enviado no comando turn (default: %(default)s)")
    p.add_argument("-cpd","--coppelia_detach", default=False,
                   action="store_true",
                   help="Flag para indicar desprender o coppelia do processo atual (default: %(default)s)")
    p.add_argument("--drive-speed", type=float, default=0.2,
                       help="m/s enviado no comando drive_distance"
                            "(default: %(default)s)")
    p.add_argument("-wstp","--wait_to_step",action="store_true", default=False,
                   help="Flag para que o proximo passo do orquestradot tenha validação manual"
                   )
    p.add_argument("--rl", metavar="MODEL_PATH", default=None,
                   help="modelo .pth (ou diretorio do treino) de "
                        "dynamic_maze_start_goal.py para planejar no lugar "
                        "do BFS (default: BFS)")
    p.add_argument("--video", choices=("sim", "client", "off"),
                   default="sim",
                   help="stream producer -- ver camera_link/ "
                        "(default: %(default)s)")
    p.add_argument("--camera-calib", default=None,
                   help="calibracao da camera para a correcao de pose "
                        "(default: camera_link/camera_calib.json; sem arquivo "
                        "usa os valores nominais da Pi Camera rev 1.3)")
    p.add_argument("--no-camera-fix", action="store_true", default=False,
                   help="desliga a correcao de pose pela camera (volta a "
                        "recentragem + varredura de antes)")
    p.add_argument("-v", "--verbose", action="store_true", default=False,
                   help="log de cada decisao do runner e de cada comando enviado "
                        "ao kart ([DEC ...]); tambem 'verbose on|off' no prompt")
    p.add_argument("--fast", action="store_true", default=False,
                   help="FAST_MODE: menos tempo parado em cada celula (sonares "
                        "amostrados em paralelo, sem recentragem fisica, uma medida "
                        "por giro, giro checado num envelope de poses); tambem "
                        "'fast on|off' no prompt")
    return p
