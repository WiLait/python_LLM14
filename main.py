from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent/"src"))
from assistant14 import main

if __name__ == "__main__" and sys.argv[1:] == ["--check"]:
    from check_results import save_report
    save_report(14)
    raise SystemExit(0)


if __name__=="__main__":
    main()
