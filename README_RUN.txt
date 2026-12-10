RxGuard - run on your Mac
1. Unzip RxGuard.zip (you get a folder called RxGuard).
2. Double-click "Start RxGuard.command".
   If macOS blocks it: right-click it -> Open -> Open (only the first time).
3. First run installs the libraries (2-5 minutes). Then your browser opens http://localhost:8501
Manual way:  cd RxGuard ; python3 -m venv .venv ; source .venv/bin/activate ; pip install -r requirements.txt ; streamlit run streamlit_app.py
