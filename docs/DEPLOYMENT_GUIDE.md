# Local deployment and operations

Use Python 3.11 and the [clean installation steps](../README.md#reproduce-from-a-clean-checkout). The tested constraints capture the direct numerical, application and notebook dependencies. Keep the source and working directory together. The editable installation supports the shared src and app packages.

For the prepared workspace, launch each process from a separate terminal.

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
.venv/bin/python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Check the UI, API health and selected profile.

```bash
curl -f http://127.0.0.1:8501/_stcore/health
curl -f http://127.0.0.1:8000/health
curl -f 'http://127.0.0.1:8000/movies?sort_by=top_rated&page_size=3'
curl -f -H 'Content-Type: application/json' -d '{"liked_movie_ids":[1,2571],"ratings":{"1":5,"2571":4},"top_n":3}' http://127.0.0.1:8000/recommendations/personalized
```

Swagger is at /docs. The UI calls the same service directly. Each process caches a copy. Keep a single worker on small machines. Only use trusted locally generated joblib files. No TMDB API key is required. Posters may be unavailable offline or change over time.

When raw files change, stop the servers, validate and preprocess again, train, regenerate figures and notebooks, test, then restart. Back up the previous matched set before rebuilding if rollback is required. Keep data/processed, artifacts, reports, experiments, config, app and src consistent. Never mix model and catalog versions. The service checks the processed manifest and item order.

For a remote demonstration, add authentication, transport protection and request limits before exposing the service. The default configuration is for a local demo. No external deployment was performed.
