-- SYNTHETIC test fixture (made up for the reader tests; not client data)
-- PostgreSQL-style dump, read as text only.
CREATE TABLE public."T0001" (
    id integer NOT NULL,
    timedate timestamp without time zone,
    depth double precision,
    value double precision,
    hide integer
);
CREATE TABLE public.timedata (
    timedate timestamp without time zone,
    realtime text
);
CREATE TABLE public.witsidcfg (
    witsid text,
    description text
);
COPY public."T0001" (id, timedate, depth, value, hide) FROM stdin;
1	2026-05-01 00:00:00	100	1.5	0
2	2026-05-01 00:00:10	101	\N	0
3	2026-05-01 00:00:20	102	2.5	1
\.
COPY public.timedata (timedate, realtime) FROM stdin;
2026-05-01 00:00:00	0001=1.5,0002=7
2026-05-01 00:00:05	0001=1.6
2026-05-01 00:00:10	0002=8,0001=1.7
\.
COPY public.witsidcfg (witsid, description) FROM stdin;
0001	Synthetic A
0002	Synthetic\tB
\.
