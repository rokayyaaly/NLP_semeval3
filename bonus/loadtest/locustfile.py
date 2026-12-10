"""Locust load test for the SenseTrack gateway.

Each simulated user sends one prediction request (one usage) and then waits 1 s ("think time").
Requests carry Cache-Control: no-cache and unique texts, so every request reaches the model:
the capacity we report is the capacity of the model tier, not of the cache.

Shapes (env LOAD_SHAPE):
  step      users rise by STEP_USERS every STEP_SECONDS up to MAX_USERS; stops early when the
            last step had more than STOP_ERROR_RATE failures or p95 above STOP_P95_MS
  constant  CONSTANT_USERS users for RUN_SECONDS (used by the failure test)
"""
import os, random

from locust import LoadTestShape, constant, task
from locust.contrib.fasthttp import FastHttpUser

API_KEY = os.getenv("SENSETRACK_KEY", "")

# Synthetic Swedish usages (written for this test; not taken from the task data). {T} marks the target.
TEMPLATES = {
    "motiv": ["Konstnären valde ett ovanligt {T} för sin nya tavla.", "Polisen undersöker vilket {T} gärningsmannen hade.",
              "Fotografen letade efter ett bra {T} i hamnen."],
    "herre": ["En äldre {T} i hatt hälsade vänligt på oss.", "Han var sin egen {T} och styrde gården själv.",
              "Mina damer och {T}, välkomna till kvällens konsert."],
    "fru": ["Hans {T} arbetade som lärare i staden.", "{T} Andersson öppnade dörren och log.", "Han presenterade sin {T} för gästerna."],
    "fröken": ["{T} delade ut nya böcker till klassen.", "En ung {T} sökte arbete vid posten.", "Barnen frågade {T} om läxan."],
    "kvinna": ["En {T} gick förbi med sin hund.", "Rätten för varje {T} att rösta infördes sent.", "Hon blev den första {T} på posten."],
    "skär": ["Båten låg förtöjd vid ett litet {T} i havet.", "Himlen var {T} och klar efter regnet.", "Fåglarna samlades på det kala {T}."],
    "dumpa": ["Företaget ville {T} gammalt avfall i skogen.", "Hon bestämde sig för att {T} honom efter sommaren.",
              "Planet var tvunget att {T} bränsle före landningen."],
    "förort": ["De flyttade till en lugn {T} norr om staden.", "Varje {T} har sitt eget bibliotek.", "Bussen till vår {T} går var tionde minut."],
    "suga": ["Barnet började {T} på tummen.", "Det här vädret brukar {T} all energi ur mig.", "Pumpen kan {T} upp vatten från brunnen."],
    "exportera": ["Sverige brukar {T} mycket järnmalm.", "Bolaget vill {T} sina varor till Asien.", "Man kan {T} tabellen som en fil."],
}
FILLER = ["igår", "i morse", "på landet", "i staden", "förra året", "i höstas", "enligt tidningen", "som vanligt", "till slut", "plötsligt"]


def make_item():
    word = random.choice(list(TEMPLATES))
    tpl = random.choice(TEMPLATES[word])
    prefix = f"{random.choice(FILLER).capitalize()} ({random.randint(1, 10**9)}): "   # unique text -> no cache reuse
    text = prefix + tpl
    start = text.index("{T}")
    form = word.capitalize() if start == len(prefix) else word
    text = text.replace("{T}", form, 1)
    return {"word": word, "text": text, "start": start, "end": start + len(form)}


class SenseTrackUser(FastHttpUser):
    wait_time = constant(float(os.getenv("THINK_TIME_S", "1")))

    @task
    def predict(self):
        with self.client.post("/v1/predict", json={"items": [make_item()]}, name="/v1/predict",
                              headers={"X-API-Key": API_KEY, "Cache-Control": "no-cache"}, catch_response=True, timeout=30) as r:
            # Successful answers are recorded per source ("model", "cache", "fallback"), so the failure test can show
            # fallback answers replacing model answers. A fallback answer is a valid (degraded) response, not an error.
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
                return
            try:
                r.request_meta["name"] = f"/v1/predict [{r.json()['results'][0]['source']}]"
            except Exception:
                r.failure("invalid JSON")


class Shape(LoadTestShape):
    mode = os.getenv("LOAD_SHAPE", "step")
    step_users, step_s = int(os.getenv("STEP_USERS", "10")), int(os.getenv("STEP_SECONDS", "60"))
    max_users = int(os.getenv("MAX_USERS", "400"))
    stop_err, stop_p95 = float(os.getenv("STOP_ERROR_RATE", "0.2")), float(os.getenv("STOP_P95_MS", "20000"))
    const_users, run_s = int(os.getenv("CONSTANT_USERS", "30")), int(os.getenv("RUN_SECONDS", "240"))
    _checked_step = -1

    def tick(self):
        t = self.get_run_time()
        if self.mode == "constant":
            return (self.const_users, self.const_users) if t < self.run_s else None
        step = int(t // self.step_s)
        if step != self._checked_step and step > 0:   # judge the step that just finished
            self._checked_step = step
            s = self.runner.stats.total
            if s.num_requests and (s.fail_ratio > self.stop_err or (s.get_current_response_time_percentile(0.95) or 0) > self.stop_p95):
                return None
        if step * self.step_users >= self.max_users:      # the step at MAX_USERS has run: done
            return None
        return min(self.max_users, (step + 1) * self.step_users), min(self.step_users, int(os.getenv("SPAWN_RATE", "50")))
