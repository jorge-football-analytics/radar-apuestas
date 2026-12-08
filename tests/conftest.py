"""Los tests usan los umbrales por defecto (los de producción), no los del .env local."""
try:
    import dotenv

    dotenv.load_dotenv = lambda *a, **k: False
except ImportError:  # pragma: no cover
    pass
