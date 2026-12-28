FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 HARNESS_HOST=0.0.0.0
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock && pip check
RUN useradd -u 10001 --create-home echoagent && mkdir /app/.harness && chown echoagent /app/.harness
COPY harness ./harness
COPY experiments/__init__.py experiments/tau_retail.py experiments/tau_retail.lock.json experiments/olist.py ./experiments/
USER echoagent
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=4s --start-period=10s --retries=5 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/runtime',timeout=3).read()"]
ENTRYPOINT ["python","-m","harness"]
CMD ["--offline"]
