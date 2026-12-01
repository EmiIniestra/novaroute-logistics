import os

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError

load_dotenv()


def get_database():
    """Devuelve la base de datos de Mongo, o None si no hay conexión.

    Nunca lanza excepciones: si falta la URI o Atlas no responde,
    la aplicacion sigue en modo local (sin persistencia).
    """
    uri = os.getenv("MONGODB_URI")
    name = os.getenv("MONGODB_DATABASE", "novaroute")
    if not uri:
        return None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        return client[name]
    except PyMongoError:
        return None