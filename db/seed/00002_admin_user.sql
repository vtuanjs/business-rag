-- +goose Up
-- Admin account for local dev/manual testing (email: admin@example.com,
-- password: password123). Same pgcrypto-hashed-at-insert-time approach as
-- 00001_demo_user.sql, but with type='ADMIN' so it can reach the /admin
-- escalation-review UI. New registrations are always USER; an admin is
-- seeded, never self-promoted. Not for anything beyond a local box.
INSERT INTO "users" (email, password, is_active, type, created_at)
VALUES (
    'admin@example.com',
    crypt('password123', gen_salt('bf')),
    true,
    'ADMIN',
    now()
)
ON CONFLICT (email) DO NOTHING;

-- +goose Down
DELETE FROM "users" WHERE email = 'admin@example.com';
