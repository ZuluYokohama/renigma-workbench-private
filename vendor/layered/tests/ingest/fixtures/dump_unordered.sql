-- SYNTHETIC test fixture (made up for the reader tests; not client data)
-- A table whose rows are not stored in time order, with one repeated time stamp.
CREATE TABLE public."T0002" (
    id integer NOT NULL,
    timedate timestamp without time zone,
    depth double precision,
    value double precision,
    hide integer
);
COPY public."T0002" (id, timedate, depth, value, hide) FROM stdin;
3	2026-05-01 00:00:20	102	3.0	0
1	2026-05-01 00:00:00	100	1.0	0
4	2026-05-01 00:00:30	103	\N	0
2	2026-05-01 00:00:10	101	2.0	0
5	2026-05-01 00:00:10	101	9.0	0
\.
