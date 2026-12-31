// Unit tests of the physics module, built into the engine's mealkit_tests (engine repo builds only; docs/ENGINE_MODULES.md "Tests").
//   mealkit_tests --only physics
#include <limits>
#include <atomic>

#include "mealkit/core/SystemRegistry.h"
#include "mealkit/core/Composition.h"
#include "mealkit/core/DetMath.h"
#include "mealkit/core/Hash.h"
#include "mealkit/core/Log.h"
#include "mealkit/core/Memory.h"
#include "mealkit/core/Random.h"
#if MEALKIT_TEST_FRONT // front end (bug reports, audio): not in the Linux/macOS headless build
#include "mealkit/platform/ProcessPool.h"
#include <chrono>
#include <thread>
#endif
#include "mealkit/core/Zip.h"
#include "mealkit/jobs/Jobs.h"
#include "mealkit/core/Clock.h"
#include "mealkit/platform/Socket.h"
#include "mealkit/core/Reflect.h"
#include "mealkit/core/TextFormat.h"
#include "mealkit/physics/PhysicsWorld.h"
#include "mealkit/platform/Input.h"
#include "mealkit/platform/Pack.h"
#include "mealkit/platform/Paths.h"

#include "TestRegistry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace mealkit;

namespace {

std::vector<u64> runPhysics(physics::PhysicsWorld& w, std::vector<physics::BodyId>& bodies, u32 ticks, u32 startTick) {
    std::vector<u64> hashes;
    for (u32 t = 0; t < ticks; ++t) {
        const u32 tick = startTick + t;
        if (tick == 30) {
            w.destroy(bodies[3]);
            physics::BodyDesc d;
            d.position = {0.5f, 12.0f, 0.25f};
            bodies[3] = w.createSphere(0.4f, d);
        }
        if (tick % 7 == 0) w.addLinearVelocity(bodies[tick % bodies.size()], {1.0f, 3.0f, -0.5f});
        w.step(1.0f / 30.0f, 2);
        Hasher h;
        w.hashState(h);
        for (physics::BodyId id : bodies) h.add(id);
        hashes.push_back(h.value);
    }
    return hashes;
}

TEST_CASE(physics, physics_snapshot) {
    physics::PhysicsWorld w;
    w.init(1024, 2);
    w.setGravity({0.0f, -20.0f, 0.0f});
    physics::BodyDesc ground;
    ground.motion = physics::Motion::Static;
    ground.position = {0.0f, -0.5f, 0.0f};
    w.createBox({20.0f, 0.5f, 20.0f}, ground);
    Pcg32 rng(7);
    std::vector<physics::BodyId> bodies;
    for (int i = 0; i < 60; ++i) {
        physics::BodyDesc d;
        d.position = {rng.range(-3.0f, 3.0f), rng.range(1.0f, 10.0f), rng.range(-3.0f, 3.0f)};
        bodies.push_back(w.createBox({0.3f, 0.3f, 0.3f}, d));
    }
    runPhysics(w, bodies, 20, 0);

    physics::PhysicsSnapshot snap;
    w.save(snap);
    const std::vector<physics::BodyId> savedBodies = bodies;
    const std::vector<u64> first = runPhysics(w, bodies, 40, 20); // bodies change at tick 30
    const physics::BodyId newBody = bodies[3];

    TEST_CHECK(w.restore(snap));
    bodies = savedBodies;
    const std::vector<u64> second = runPhysics(w, bodies, 40, 20);
    TEST_CHECK(first == second);
    TEST_CHECK(bodies[3] == newBody); // the recreated body's id is the same too
    TEST_CHECK(w.bodyCount() == 61);
    std::printf("  physics snapshot: %zu bytes for 61 bodies\n", snap.byteSize());
}

// E7 links: five kinds between a static anchor and a hanging box, the same result with 1 and 4 threads, restore gives the same run, a weak link breaks
TEST_CASE(physics, physics_links) {
    auto run = [](u32 threads, bool restoreMidway, f32 breakForce, bool& broken) {
        physics::PhysicsWorld w;
        w.init(1024, threads);
        w.setGravity({0.0f, -10.0f, 0.0f});
        physics::BodyDesc fixedBody;
        fixedBody.motion = physics::Motion::Static;
        fixedBody.position = {0.0f, 10.0f, 0.0f};
        const physics::BodyId anchor = w.createBox({0.2f, 0.2f, 0.2f}, fixedBody);
        std::vector<physics::BodyId> boxes;
        for (u32 i = 0; i < 5; ++i) {
            physics::BodyDesc d;
            d.position = {static_cast<f32>(i) * 2.0f - 4.0f, 8.0f, 0.0f};
            const physics::BodyId box = w.createBox({0.3f, 0.3f, 0.3f}, d);
            boxes.push_back(box);
            physics::LinkDesc l;
            l.kind = static_cast<physics::LinkKind>(i);
            l.pivot = {d.position.x, 10.0f, 0.0f};
            l.pivot2 = d.position;
            l.axis = i == 1 ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
            l.limitMin = i == 1 ? -1.0f : 0.0f;
            l.limitMax = i == 1 ? 1.0f : 0.0f;
            l.breakForce = i == 3 ? breakForce : 0.0f;
            TEST_CHECK(w.createLink(anchor, box, l) != physics::kInvalidLink);
        }
        TEST_CHECK(w.linkCount() == 5);
        physics::PhysicsSnapshot snap;
        for (int tick = 0; tick < 90; ++tick) {
            if (tick == 30) w.save(snap);
            if (tick == 60 && restoreMidway) {
                TEST_CHECK(w.restore(snap));
                tick = 30;
                restoreMidway = false;
            }
            w.step(1.0f / 30.0f);
        }
        broken = w.linkBroken(3);
        Hasher h;
        w.hashState(h);
        return h.value;
    };
    bool b1 = false, b4 = false, br = false, weak = false;
    const u64 one = run(1, false, 0.0f, b1);
    const u64 four = run(4, false, 0.0f, b4);
    const u64 restored = run(2, true, 0.0f, br);
    TEST_CHECK(one == four);
    TEST_CHECK(one == restored);
    TEST_CHECK(!b1 && !b4 && !br);
    run(2, false, 1.0f, weak); // 1 N cannot hold a hanging box
    TEST_CHECK(weak);
}

// Late join: a snapshot written as bytes gives the same result even when cleared into and loaded in another World (with other bodies)
// 2D games (PhysicsWorld::setPlane2D): bodies knocked sideways and spun stay on z = 0 and turn only about z; characters too
TEST_CASE(physics, physics_plane2d) {
    physics::PhysicsWorld w;
    w.init(256, 1);
    w.setPlane2D(true);
    w.setGravity({0.0f, -20.0f, 0.0f});
    physics::BodyDesc ground;
    ground.motion = physics::Motion::Static;
    ground.position = {0.0f, -0.5f, 0.0f};
    w.createBox({20.0f, 0.5f, 20.0f}, ground);
    physics::BodyDesc slope; // tilted about x: would slide boxes toward -z/+z in 3D
    slope.motion = physics::Motion::Static;
    slope.position = {0.0f, 1.0f, 0.0f};
    slope.rotation = quatFromAxisAngle({1.0f, 0.0f, 0.0f}, 0.5f);
    w.createBox({2.0f, 0.2f, 2.0f}, slope);
    physics::BodyDesc d;
    d.position = {0.3f, 4.0f, 0.0f};
    const physics::BodyId box = w.createBox({0.3f, 0.3f, 0.3f}, d);
    w.setLinearVelocity(box, {2.0f, 0.0f, 5.0f});
    physics::CharacterDesc cd;
    cd.position = {-4.0f, 1.0f, 0.0f};
    const physics::CharacterId character = w.createCharacter(cd);
    for (int i = 0; i < 120; ++i) {
        w.moveCharacter(character, {1.0f, 0.0f, 3.0f}, {0.0f, -20.0f, 0.0f}, 1.0f / 30.0f, 0.3f, 0.3f);
        w.step(1.0f / 30.0f);
    }
    TEST_CHECK(std::abs(w.position(box).z) < 1e-4f);
    const Quat q = w.rotation(box); // only about z: x and y parts stay 0
    TEST_CHECK(std::abs(q.x) < 1e-4f && std::abs(q.y) < 1e-4f);
    TEST_CHECK(std::abs(w.characterPosition(character).z) < 1e-4f);
    TEST_CHECK(w.characterPosition(character).x > -3.0f); // it still moved along x
}

// Water (applyBuoyancy): light bodies float half under, heavy ones sink, the flow carries them, and the result is the same across
// thread counts and a snapshot restore
TEST_CASE(physics, physics_buoyancy) {
    constexpr f32 kDt = 1.0f / 30.0f;
    bool returns = true;
    auto run = [&](u32 threads, bool restore) {
        physics::PhysicsWorld w;
        w.init(64, threads);
        w.setGravity({0.0f, -20.0f, 0.0f});
        physics::BodyDesc d;
        d.position = {0.0f, 2.0f, 0.0f};
        d.rotation = quatFromAxisAngle({0.0f, 0.0f, 1.0f}, 0.3f);
        const physics::BodyId light = w.createBox({0.5f, 0.5f, 0.5f}, d);
        d.position = {5.0f, 2.0f, 0.0f};
        const physics::BodyId heavy = w.createBox({0.5f, 0.5f, 0.5f}, d);
        physics::BodyDesc fixed;
        fixed.motion = physics::Motion::Static;
        fixed.position = {10.0f, -1.0f, 0.0f};
        const physics::BodyId wall = w.createBox({0.5f, 0.5f, 0.5f}, fixed);

        physics::BuoyancyDesc floats;
        floats.buoyancy = 2.0f;
        floats.linearDrag = 1.0f;
        floats.angularDrag = 0.5f;
        physics::BuoyancyDesc sinks = floats;
        sinks.buoyancy = 0.5f;
        returns &= !w.applyBuoyancy(light, 0.0f, floats, kDt); // still above the water
        returns &= !w.applyBuoyancy(wall, 0.0f, floats, kDt);  // static

        auto tick = [&] {
            w.applyBuoyancy(light, 0.0f, floats, kDt);
            w.applyBuoyancy(heavy, 0.0f, sinks, kDt);
            w.step(kDt, 2);
        };
        for (int i = 0; i < 100; ++i) tick();
        physics::PhysicsSnapshot snap;
        w.save(snap);
        for (int i = 0; i < 100; ++i) tick();
        if (restore) {
            returns &= w.restore(snap);
            for (int i = 0; i < 100; ++i) tick();
        }
        for (int i = 0; i < 400; ++i) tick();
        TEST_CHECK(std::abs(w.position(light).y) < 0.15f); // twice the lift of its weight: rests half under
        TEST_CHECK(w.position(heavy).y < -3.0f);
        TEST_CHECK(!w.isActive(light)); // settled: asleep, not kept awake by the water

        const f32 x = w.position(light).x;
        floats.flow = {1.0f, 0.0f, 0.0f};
        w.addLinearVelocity(light, {0.0f, -0.5f, 0.0f}); // wakes it (a sleeping body ignores the water)
        for (int i = 0; i < 90; ++i) tick();
        TEST_CHECK(w.position(light).x > x + 0.5f);
        Hasher h;
        w.hashState(h);
        return h.value;
    };
    const u64 one = run(1, false);
    TEST_CHECK(one == run(4, false));
    TEST_CHECK(one == run(2, true));
    TEST_CHECK(returns);
}

TEST_CASE(physics, physics_snapshot_bytes) {
    auto build = [](physics::PhysicsWorld& w, int count, std::vector<physics::BodyId>& bodies) {
        w.init(1024, 2);
        w.setGravity({0.0f, -20.0f, 0.0f});
        physics::BodyDesc ground;
        ground.motion = physics::Motion::Static;
        ground.position = {0.0f, -0.5f, 0.0f};
        w.createBox({20.0f, 0.5f, 20.0f}, ground);
        Pcg32 rng(9);
        for (int i = 0; i < count; ++i) {
            physics::BodyDesc d;
            d.position = {rng.range(-3.0f, 3.0f), rng.range(1.0f, 10.0f), rng.range(-3.0f, 3.0f)};
            bodies.push_back(i % 2 ? w.createSphere(0.3f, d) : w.createCapsule(0.3f, 0.2f, d));
        }
    };
    physics::PhysicsWorld host, joiner;
    std::vector<physics::BodyId> hostBodies, joinerBodies;
    build(host, 40, hostBodies);
    build(joiner, 7, joinerBodies); // different shapes for the same ids
    runPhysics(host, hostBodies, 20, 0);

    physics::PhysicsSnapshot snap, received;
    host.save(snap);
    std::vector<u8> bytes;
    snap.write(bytes);
    TEST_CHECK(received.read(bytes.data(), bytes.size()));
    TEST_CHECK(!received.read(bytes.data(), bytes.size() / 2)); // truncated data
    for (size_t at = 0; at < bytes.size(); at += 1 + bytes.size() / 97) { // any changed byte is refused before Jolt sees it
        std::vector<u8> damaged = bytes;
        damaged[at] ^= 0x10;
        TEST_CHECK(!received.read(damaged.data(), damaged.size()));
    }
    joiner.clearBodies();
    TEST_CHECK(joiner.restore(received));
    joinerBodies = hostBodies;
    const std::vector<u64> a = runPhysics(host, hostBodies, 40, 20);
    const std::vector<u64> b = runPhysics(joiner, joinerBodies, 40, 20);
    TEST_CHECK(a == b);
    std::printf("  physics snapshot bytes: %zu for 41 bodies\n", bytes.size());
}

// Contact events: the same list (sort order) even with different physics thread counts, and the same hash
std::vector<physics::ContactEvent> runContacts(u32 threads, u64& hash) {
    physics::PhysicsWorld w;
    w.init(1024, threads);
    w.setGravity({0.0f, -20.0f, 0.0f});
    w.setContactEvents(1.0f, 16);
    physics::BodyDesc ground;
    ground.motion = physics::Motion::Static;
    ground.position = {0.0f, -0.5f, 0.0f};
    w.createBox({20.0f, 0.5f, 20.0f}, ground);
    Pcg32 rng(11);
    for (int i = 0; i < 200; ++i) {
        physics::BodyDesc d;
        d.position = {rng.range(-4.0f, 4.0f), rng.range(1.0f, 12.0f), rng.range(-4.0f, 4.0f)};
        w.createBox({0.25f, 0.25f, 0.25f}, d);
    }
    std::vector<physics::ContactEvent> all;
    for (int t = 0; t < 60; ++t) {
        w.step(1.0f / 30.0f, 2);
        TEST_CHECK(w.contacts().size() <= 16);
        for (size_t i = 1; i < w.contacts().size(); ++i) TEST_CHECK(w.contacts()[i - 1].speed >= w.contacts()[i].speed);
        all.insert(all.end(), w.contacts().begin(), w.contacts().end());
    }
    Hasher h;
    w.hashState(h);
    hash = h.value;
    return all;
}

TEST_CASE(physics, physics_contact_events) {
    u64 hashOne = 0, hashFour = 0;
    const std::vector<physics::ContactEvent> one = runContacts(1, hashOne);
    const std::vector<physics::ContactEvent> four = runContacts(4, hashFour);
    TEST_CHECK(!one.empty() && one.size() == four.size() && hashOne == hashFour);
    for (size_t i = 0; i < one.size() && i < four.size(); ++i)
        TEST_CHECK(one[i].a == four[i].a && one[i].b == four[i].b && one[i].speed == four[i].speed &&
                   one[i].point.x == four[i].point.x && one[i].point.y == four[i].point.y);
    std::printf("  contact events: %zu in 60 ticks\n", one.size());
}

// wake(): what slept on a body that goes away falls, what is elsewhere sleeps on. bounds(): the body's box in the world
TEST_CASE(physics, physics_wake) {
    physics::PhysicsWorld w;
    w.init(16, 1);
    w.setGravity({0.0f, -10.0f, 0.0f});
    physics::BodyDesc d;
    d.motion = physics::Motion::Static;
    d.position = {0.0f, 1.0f, 0.0f};
    const physics::BodyId table = w.createBox({1.0f, 1.0f, 1.0f}, d);
    d.position = {10.0f, 1.0f, 0.0f};
    w.createBox({1.0f, 1.0f, 1.0f}, d);
    d.motion = physics::Motion::Dynamic;
    d.position = {0.0f, 2.31f, 0.0f};
    const physics::BodyId on = w.createBox({0.3f, 0.3f, 0.3f}, d);
    d.position = {10.0f, 2.31f, 0.0f};
    const physics::BodyId other = w.createBox({0.3f, 0.3f, 0.3f}, d);
    for (int i = 0; i < 60; ++i) w.step(1.0f / 30.0f, 1);
    TEST_CHECK(!w.isActive(on) && !w.isActive(other));
    Vec3 lo, hi;
    w.bounds(table, lo, hi);
    TEST_CHECK(std::abs(lo.y) < 1e-4f && std::abs(hi.y - 2.0f) < 1e-4f && std::abs(lo.x + 1.0f) < 1e-4f);
    w.destroy(table);
    w.wake(lo - Vec3{0.1f, 0.1f, 0.1f}, hi + Vec3{0.1f, 0.1f, 0.1f});
    TEST_CHECK(w.isActive(on) && !w.isActive(other));
    for (int i = 0; i < 10; ++i) w.step(1.0f / 30.0f, 1);
    TEST_CHECK(w.position(on).y < 2.0f);
}

// Mesh shape (static triangle mesh, asset::Model::collisionTriangles): a closed 2 m box wound outward. A ray from above hits its top,
// a sphere dropped on it comes to rest on it, and a mesh's body is static whatever the desc says
TEST_CASE(physics, physics_mesh) {
    physics::PhysicsWorld w;
    w.init(64, 2);
    w.setGravity({0.0f, -20.0f, 0.0f});
    const Vec3 c[8] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
    // quads as (a, b, c, d) with cross(b - a, d - a) pointing out
    const int quads[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 4, 7, 3}, {1, 2, 6, 5}, {3, 7, 6, 2}, {0, 1, 5, 4}};
    std::vector<Vec3> tris;
    for (const auto& q : quads) {
        for (int k : {q[0], q[1], q[2], q[0], q[2], q[3]}) tris.push_back(c[k]);
        TEST_CHECK(dot(cross(c[q[1]] - c[q[0]], c[q[3]] - c[q[0]]), (c[q[0]] + c[q[2]]) * 0.5f) > 0.0f); // outward
    }
    physics::BodyDesc d;
    d.motion = physics::Motion::Dynamic; // ignored: meshes are static
    const physics::BodyId mesh = w.createMesh(tris.data(), static_cast<u32>(tris.size() / 3), d);
    TEST_CHECK(mesh != physics::kInvalidBody);
    TEST_CHECK(w.createMesh(nullptr, 0, d) == physics::kInvalidBody);
    physics::RayHit hit;
    TEST_CHECK(w.castRay({0.2f, 5.0f, 0.3f}, {0.0f, -10.0f, 0.0f}, hit) && hit.body == mesh && std::fabs(hit.fraction - 0.4f) < 1e-3f);
    physics::BodyDesc ball;
    ball.position = {0.3f, 4.0f, -0.2f};
    const physics::BodyId b = w.createSphere(0.5f, ball);
    for (int i = 0; i < 120; ++i) w.step(1.0f / 30.0f, 2);
    TEST_CHECK(std::fabs(w.position(b).y - 1.5f) < 0.05f);
    TEST_CHECK(w.position(mesh).y == 0.0f);
}

// What a navmesh bake sees: every static shape in world space with outward faces, nothing that moves
TEST_CASE(physics, static_triangles) {
    physics::PhysicsWorld w;
    w.init(64, 1);
    std::vector<Vec3> tris;
    w.staticTriangles(tris);
    TEST_CHECK(tris.empty());
    physics::BodyDesc d;
    d.motion = physics::Motion::Static;
    d.position = {10.0f, 2.0f, -4.0f};
    w.createBox({1.0f, 2.0f, 3.0f}, d);
    w.staticTriangles(tris);
    TEST_CHECK(tris.size() == 12 * 3);
    Vec3 lo = tris[0], hi = tris[0];
    for (size_t i = 0; i < tris.size(); i += 3) {
        const Vec3 center = (tris[i] + tris[i + 1] + tris[i + 2]) / 3.0f;
        TEST_CHECK(dot(cross(tris[i + 1] - tris[i], tris[i + 2] - tris[i]), center - d.position) > 0.0f); // faces point out
        for (size_t k = i; k < i + 3; ++k) {
            lo = {std::min(lo.x, tris[k].x), std::min(lo.y, tris[k].y), std::min(lo.z, tris[k].z)};
            hi = {std::max(hi.x, tris[k].x), std::max(hi.y, tris[k].y), std::max(hi.z, tris[k].z)};
        }
    }
    TEST_CHECK(length(lo - Vec3{9.0f, 0.0f, -7.0f}) < 1e-4f && length(hi - Vec3{11.0f, 4.0f, -1.0f}) < 1e-4f);

    const size_t box = tris.size();
    d.motion = physics::Motion::Dynamic;
    w.createBox({1.0f, 1.0f, 1.0f}, d);
    tris.clear();
    w.staticTriangles(tris);
    TEST_CHECK(tris.size() == box); // a moving body isn't level geometry

    const f32 heights[9] = {0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f}; // a ridge along z
    d.position = {};
    w.createHeightField(heights, 3, {}, 1.0f, 1.0f, d);
    tris.clear();
    w.staticTriangles(tris);
    TEST_CHECK(tris.size() == box + 8 * 3);
    f32 top = 0.0f;
    for (size_t i = box; i < tris.size(); i += 3) {
        TEST_CHECK(cross(tris[i + 1] - tris[i], tris[i + 2] - tris[i]).y > 0.0f); // terrain faces up
        for (size_t k = i; k < i + 3; ++k) top = std::max(top, tris[k].y);
    }
    TEST_CHECK(std::fabs(top - 1.0f) < 1e-2f);
}

} // namespace
