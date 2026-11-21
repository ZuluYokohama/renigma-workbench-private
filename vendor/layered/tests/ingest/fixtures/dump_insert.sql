-- SYNTHETIC test fixture (made up for the reader tests; not client data)
CREATE TABLE readings (
  stamp varchar(32),
  label varchar(32),
  v1 double,
  v2 double
);
INSERT INTO readings (stamp, label, v1, v2) VALUES ('2026-06-01 12:00:00', 'a, (b)', 1.0, NULL),
  ('2026-06-01 12:00:01', 'it''s', 2.0, 20.0);
INSERT INTO readings VALUES ('2026-06-01 12:00:02', NULL, NULL, 30.0);
