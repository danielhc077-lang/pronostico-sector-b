FROM python:3.11-slim

WORKDIR /code

COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

RUN useradd --create-home --shell /bin/bash appuser

COPY ./app.py /code/app.py
COPY ./index.html /code/index.html
COPY ./registro.json /code/registro.json
COPY ./artefactos /code/artefactos
RUN chown -R appuser:appuser /code

USER appuser
EXPOSE 8000
CMD sh -c "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"