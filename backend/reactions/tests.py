import time
from unittest import mock

from django.core.cache import cache
from django.test import TestCase

from . import stream_state
from .stream_state import (
    HEARTBEAT_TIMEOUT, is_locked_for, release_if_owner, state, touch_heartbeat,
)


class LabLockTests(TestCase):
    """The one-student-at-a-time lock must never get stuck."""

    def setUp(self):
        cache.clear()
        state["running"] = True
        state["owner"] = "alice"
        state["reaction_type"] = "blue_litmus"
        state["last_heartbeat"] = time.time()

    def test_other_students_are_blocked_while_owner_is_active(self):
        self.assertTrue(is_locked_for("bob"))
        self.assertTrue(is_locked_for(None))

    def test_owner_is_never_blocked_by_their_own_lock(self):
        self.assertFalse(is_locked_for("alice"))

    def test_lock_expires_when_owner_stops_sending_heartbeats(self):
        later = time.time() + HEARTBEAT_TIMEOUT + 1
        with mock.patch.object(stream_state.time, "time", return_value=later):
            self.assertFalse(is_locked_for("bob"))

    def test_heartbeat_keeps_the_lock_alive(self):
        later = time.time() + HEARTBEAT_TIMEOUT + 1
        with mock.patch.object(stream_state.time, "time", return_value=later):
            touch_heartbeat("alice")
            self.assertTrue(is_locked_for("bob"))

    def test_only_the_owner_can_refresh_the_heartbeat(self):
        before = state.get("last_heartbeat")
        later = time.time() + HEARTBEAT_TIMEOUT + 1
        with mock.patch.object(stream_state.time, "time", return_value=later):
            touch_heartbeat("bob")
            self.assertEqual(state.get("last_heartbeat"), before)
            self.assertFalse(is_locked_for("bob"))

    def test_owner_disconnect_releases_lock_but_keeps_the_experiment(self):
        release_if_owner("alice")
        self.assertFalse(is_locked_for("bob"))
        self.assertEqual(state.get("reaction_type"), "blue_litmus")

    def test_non_owner_disconnect_does_not_release_lock(self):
        release_if_owner("bob")
        self.assertTrue(is_locked_for("carol"))


class LabLockApiTests(TestCase):
    def setUp(self):
        cache.clear()

    def test_second_student_gets_409_until_first_student_leaves(self):
        alice, bob = self.client_class(), self.client_class()

        self.assertEqual(alice.post("/api/reactions/start/", {"reaction_type": "blue_litmus"},
                                    content_type="application/json").status_code, 200)
        self.assertEqual(bob.post("/api/reactions/start/", {"reaction_type": "red_litmus"},
                                  content_type="application/json").status_code, 409)

        alice.post("/api/reactions/stop/")
        self.assertEqual(bob.post("/api/reactions/start/", {"reaction_type": "red_litmus"},
                                  content_type="application/json").status_code, 200)

    def test_frontend_routes_do_not_shadow_the_api(self):
        self.assertEqual(self.client.get("/api/reactions/current/").status_code, 200)
        self.assertEqual(self.client.get("/api/does-not-exist/").status_code, 404)
