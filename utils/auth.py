import json
import os
import bcrypt

CREDENTIALS_FILE = "data/users.json"

class Authenticator:
    def __init__(self):
        # Ensure the data directory exists
        os.makedirs("data", exist_ok=True)
        # Initialize users file if it doesn't exist
        if not os.path.exists(CREDENTIALS_FILE):
            with open(CREDENTIALS_FILE, "w") as f:
                json.dump({}, f)

    def _load_users(self):
        with open(CREDENTIALS_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}

    def _save_users(self, users):
        with open(CREDENTIALS_FILE, "w") as f:
            json.dump(users, f, indent=4)

    def create_user(self, username, password):
        """Creates a new user with a bcrypt hashed password. Returns True if successful, False if user exists."""
        users = self._load_users()
        if username in users:
            return False  # User already exists
        
        # Hash the password
        salt = bcrypt.gensalt()
        hashed_password = bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')
        
        users[username] = {"password": hashed_password}
        self._save_users(users)
        return True

    def verify_user(self, username, password):
        """Verifies if the given password matches the stored bcrypt hash for the username."""
        users = self._load_users()
        if username not in users:
            return False
            
        stored_hash = users[username]["password"].encode('utf-8')
        
        try:
            # Check if the provided password matches the stored hash
            return bcrypt.checkpw(password.encode('utf-8'), stored_hash)
        except Exception:
            return False
