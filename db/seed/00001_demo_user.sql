-- +goose Up
-- Demo account for local dev/manual testing (email: demo@example.com,
-- password: password123 — hashed at insert time with pgcrypto's crypt()
-- (bcrypt), which auth.security's CryptContext accepts alongside argon2
-- precisely so seed files don't need a hash precomputed in Python. Not for
-- anything beyond a local box.
INSERT INTO "users" (email, password, is_active, created_at)
VALUES (
    'demo@example.com',
    crypt('password123', gen_salt('bf')),
    true,
    now()
)
ON CONFLICT (email) DO NOTHING;

-- +goose Down
DELETE FROM "users" WHERE email = 'demo@example.com';
