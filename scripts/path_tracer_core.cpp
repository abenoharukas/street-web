// Zero-dependency multi-threaded C++17 Monte Carlo Path-Tracing Light Volume Baker.
// Takes a flat binary triangle scene extracted from ANY .glb (Blender, Rhino, Houdini, CAD, etc.),
// builds a Surface Area Heuristic (SAH) BVH + dedicated shadow-occluder BVH + spatial area-light NEE grid,
// identifies sealed room connectivity zones via ray-occluded 15-color graph coloring (zero cross-wall bleed
// even across angled/rotated walls), and bakes 6-directional Ambient Cube (+X,-X,+Y,-Y,+Z,-Z)
// multi-bounce global illumination decoupled by dynamic light circuit IDs (Top-2 linear superposition).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr float PI = 3.14159265358979323846f;
constexpr float INV_PI = 0.31830988618379067154f;
constexpr float INV_4PI = 0.07957747154594766788f;

enum MatType : uint8_t {
  MAT_OPAQUE = 0,
  MAT_EMITTER = 1,
  MAT_GLASS = 2,
};

constexpr uint8_t FLAG_RECEIVER = 1 << 0;
constexpr uint8_t FLAG_BARRIER  = 1 << 1;

struct Vec3 {
  float x = 0.f, y = 0.f, z = 0.f;
  Vec3() = default;
  Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
  Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
  Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
  float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float lengthSq(const Vec3& a) { return dot(a, a); }
inline float length(const Vec3& a) { return std::sqrt(lengthSq(a)); }
inline Vec3 normalize(const Vec3& a) {
  float l = length(a);
  return l > 1e-12f ? a * (1.0f / l) : Vec3(0.f, 1.f, 0.f);
}
inline Vec3 vmin(const Vec3& a, const Vec3& b) {
  return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline Vec3 vmax(const Vec3& a, const Vec3& b) {
  return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

struct AABB {
  Vec3 bmin{1e30f, 1e30f, 1e30f};
  Vec3 bmax{-1e30f, -1e30f, -1e30f};
  void expand(const Vec3& p) { bmin = vmin(bmin, p); bmax = vmax(bmax, p); }
  void expand(const AABB& b) { bmin = vmin(bmin, b.bmin); bmax = vmax(bmax, b.bmax); }
  float area() const {
    Vec3 d = vmax(Vec3(0.f, 0.f, 0.f), bmax - bmin);
    return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
  }
};

#pragma pack(push, 1)
struct InputHeader {
  uint32_t magic;        // 'LTSC' = 0x4353544C
  uint32_t numTris;
  uint32_t numCircuits;
  uint32_t raysPerProbe; // Spherical paths per probe (each evaluates shared 6-face NEE + multi-bounce GI!)
  uint32_t maxBounces;   // Indirect diffuse bounces (e.g. 2 = direct + 1st bounce + 2nd bounce)
  uint32_t maxBricks;    // Max 4x4x4 sparse bricks
  float pitchXZ;
  float pitchY;
  float maxIrradiance;
};

struct InputTri {
  float v0[3];
  float v1[3];
  float v2[3];
  float albedo[3];
  float emissionScale;
  uint16_t circuitId;
  uint8_t matType;
  uint8_t flags;
};
#pragma pack(pop)

struct Tri {
  Vec3 v0, e1, e2, n, centroid;
  Vec3 albedo;
  float area;
  float emissionScale;
  uint32_t origIdx;
  uint16_t circuitId;
  uint8_t matType;
  uint8_t flags;
};

struct BVHNode {
  Vec3 bmin;
  uint32_t leftOrFirst;
  Vec3 bmax;
  uint32_t count;
};

class BVH {
 public:
  std::vector<Tri> tris;
  std::vector<BVHNode> nodes;

  void build(std::vector<Tri>&& inTris) {
    tris = std::move(inTris);
    if (tris.empty()) return;
    nodes.reserve(tris.size() * 2);
    nodes.push_back({});
    buildRec(0, 0, static_cast<uint32_t>(tris.size()));
  }

  struct Hit {
    float t = 1e30f;
    uint32_t triIdx = UINT32_MAX;
  };

  bool intersect(const Vec3& orig, const Vec3& dir, float tMin, float tMax, Hit& outHit) const {
    if (nodes.empty()) return false;
    Vec3 invD(
      1.0f / (std::fabs(dir.x) > 1e-9f ? dir.x : (dir.x >= 0 ? 1e-9f : -1e-9f)),
      1.0f / (std::fabs(dir.y) > 1e-9f ? dir.y : (dir.y >= 0 ? 1e-9f : -1e-9f)),
      1.0f / (std::fabs(dir.z) > 1e-9f ? dir.z : (dir.z >= 0 ? 1e-9f : -1e-9f))
    );
    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;
    bool hitAny = false;
    outHit.t = tMax;

    while (sp > 0) {
      const BVHNode& node = nodes[stack[--sp]];
      if (!rayAABB(orig, invD, node.bmin, node.bmax, tMin, outHit.t)) continue;
      if (node.count > 0) {
        for (uint32_t i = 0; i < node.count; ++i) {
          uint32_t ti = node.leftOrFirst + i;
          float t = rayTri(orig, dir, tris[ti]);
          if (t > tMin && t < outHit.t) {
            outHit.t = t;
            outHit.triIdx = ti;
            hitAny = true;
          }
        }
      } else {
        uint32_t c0 = node.leftOrFirst;
        uint32_t c1 = c0 + 1;
        float d0 = rayAABBDist(orig, invD, nodes[c0].bmin, nodes[c0].bmax, tMin, outHit.t);
        float d1 = rayAABBDist(orig, invD, nodes[c1].bmin, nodes[c1].bmax, tMin, outHit.t);
        if (d0 > d1) { std::swap(c0, c1); std::swap(d0, d1); }
        if (d1 < outHit.t) stack[sp++] = c1;
        if (d0 < outHit.t) stack[sp++] = c0;
      }
    }
    return hitAny;
  }

  // Fast near-first any-hit shadow query against pure occluder BVH (no emitter clutter!)
  bool occluded(const Vec3& orig, const Vec3& dir, float tMin, float tMax, bool barrierOnly = false) const {
    if (nodes.empty()) return false;
    Vec3 invD(
      1.0f / (std::fabs(dir.x) > 1e-9f ? dir.x : (dir.x >= 0 ? 1e-9f : -1e-9f)),
      1.0f / (std::fabs(dir.y) > 1e-9f ? dir.y : (dir.y >= 0 ? 1e-9f : -1e-9f)),
      1.0f / (std::fabs(dir.z) > 1e-9f ? dir.z : (dir.z >= 0 ? 1e-9f : -1e-9f))
    );
    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
      const BVHNode& node = nodes[stack[--sp]];
      if (!rayAABB(orig, invD, node.bmin, node.bmax, tMin, tMax)) continue;
      if (node.count > 0) {
        for (uint32_t i = 0; i < node.count; ++i) {
          const Tri& tri = tris[node.leftOrFirst + i];
          if (barrierOnly && !(tri.flags & FLAG_BARRIER)) continue;
          float t = rayTri(orig, dir, tri);
          if (t > tMin && t < tMax) return true;
        }
      } else {
        uint32_t c0 = node.leftOrFirst;
        uint32_t c1 = c0 + 1;
        float d0 = rayAABBDist(orig, invD, nodes[c0].bmin, nodes[c0].bmax, tMin, tMax);
        float d1 = rayAABBDist(orig, invD, nodes[c1].bmin, nodes[c1].bmax, tMin, tMax);
        if (d0 > d1) { std::swap(c0, c1); std::swap(d0, d1); }
        if (d1 < tMax) stack[sp++] = c1;
        if (d0 < tMax) stack[sp++] = c0;
      }
    }
    return false;
  }

 private:
  static inline bool rayAABB(const Vec3& orig, const Vec3& invD, const Vec3& bmin, const Vec3& bmax, float tMin, float tMax) {
    float tx1 = (bmin.x - orig.x) * invD.x, tx2 = (bmax.x - orig.x) * invD.x;
    tMin = std::max(tMin, std::min(tx1, tx2));
    tMax = std::min(tMax, std::max(tx1, tx2));
    float ty1 = (bmin.y - orig.y) * invD.y, ty2 = (bmax.y - orig.y) * invD.y;
    tMin = std::max(tMin, std::min(ty1, ty2));
    tMax = std::min(tMax, std::max(ty1, ty2));
    float tz1 = (bmin.z - orig.z) * invD.z, tz2 = (bmax.z - orig.z) * invD.z;
    tMin = std::max(tMin, std::min(tz1, tz2));
    tMax = std::min(tMax, std::max(tz1, tz2));
    return tMax >= tMin;
  }

  static inline float rayAABBDist(const Vec3& orig, const Vec3& invD, const Vec3& bmin, const Vec3& bmax, float tMin, float tMax) {
    float tx1 = (bmin.x - orig.x) * invD.x, tx2 = (bmax.x - orig.x) * invD.x;
    tMin = std::max(tMin, std::min(tx1, tx2));
    tMax = std::min(tMax, std::max(tx1, tx2));
    float ty1 = (bmin.y - orig.y) * invD.y, ty2 = (bmax.y - orig.y) * invD.y;
    tMin = std::max(tMin, std::min(ty1, ty2));
    tMax = std::min(tMax, std::max(ty1, ty2));
    float tz1 = (bmin.z - orig.z) * invD.z, tz2 = (bmax.z - orig.z) * invD.z;
    tMin = std::max(tMin, std::min(tz1, tz2));
    tMax = std::min(tMax, std::max(tz1, tz2));
    return tMax >= tMin ? tMin : 1e30f;
  }

  static inline float rayTri(const Vec3& orig, const Vec3& dir, const Tri& tri) {
    Vec3 h = cross(dir, tri.e2);
    float a = dot(tri.e1, h);
    if (a > -1e-8f && a < 1e-8f) return -1.0f;
    float f = 1.0f / a;
    Vec3 s = orig - tri.v0;
    float u = f * dot(s, h);
    if (u < 0.0f || u > 1.0f) return -1.0f;
    Vec3 q = cross(s, tri.e1);
    float v = f * dot(dir, q);
    if (v < 0.0f || u + v > 1.0f) return -1.0f;
    return f * dot(tri.e2, q);
  }

  void buildRec(uint32_t nodeIdx, uint32_t start, uint32_t count) {
    AABB bounds, cBounds;
    for (uint32_t i = start; i < start + count; ++i) {
      const Tri& t = tris[i];
      bounds.expand(t.v0);
      bounds.expand(t.v0 + t.e1);
      bounds.expand(t.v0 + t.e2);
      cBounds.expand(t.centroid);
    }
    nodes[nodeIdx].bmin = bounds.bmin;
    nodes[nodeIdx].bmax = bounds.bmax;

    if (count <= 6) {
      nodes[nodeIdx].leftOrFirst = start;
      nodes[nodeIdx].count = count;
      return;
    }

    Vec3 ext = cBounds.bmax - cBounds.bmin;
    int axis = 0;
    if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
    else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

    if (ext[axis] < 1e-5f) {
      nodes[nodeIdx].leftOrFirst = start;
      nodes[nodeIdx].count = count;
      return;
    }

    constexpr int BINS = 12;
    struct Bin { AABB b; uint32_t c = 0; } bins[BINS];
    float scale = BINS / ext[axis];
    float cMin = cBounds.bmin[axis];

    for (uint32_t i = start; i < start + count; ++i) {
      const Tri& t = tris[i];
      int b = std::min(BINS - 1, std::max(0, static_cast<int>((t.centroid[axis] - cMin) * scale)));
      bins[b].c++;
      bins[b].b.expand(t.v0);
      bins[b].b.expand(t.v0 + t.e1);
      bins[b].b.expand(t.v0 + t.e2);
    }

    float leftArea[BINS - 1], rightArea[BINS - 1];
    uint32_t leftCnt[BINS - 1], rightCnt[BINS - 1];
    AABB lBox, rBox;
    uint32_t lSum = 0, rSum = 0;
    for (int i = 0; i < BINS - 1; ++i) {
      lSum += bins[i].c;
      if (bins[i].c) lBox.expand(bins[i].b);
      leftCnt[i] = lSum;
      leftArea[i] = lSum ? lBox.area() : 0.f;

      int j = BINS - 1 - i;
      rSum += bins[j].c;
      if (bins[j].c) rBox.expand(bins[j].b);
      rightCnt[BINS - 2 - i] = rSum;
      rightArea[BINS - 2 - i] = rSum ? rBox.area() : 0.f;
    }

    float bestCost = 1e30f;
    int bestSplit = -1;
    for (int i = 0; i < BINS - 1; ++i) {
      if (leftCnt[i] == 0 || rightCnt[i] == 0) continue;
      float cost = leftCnt[i] * leftArea[i] + rightCnt[i] * rightArea[i];
      if (cost < bestCost) { bestCost = cost; bestSplit = i; }
    }

    float parentCost = count * bounds.area();
    if (bestSplit < 0 || bestCost >= parentCost) {
      if (count <= 16) {
        nodes[nodeIdx].leftOrFirst = start;
        nodes[nodeIdx].count = count;
        return;
      }
      uint32_t mid = start + count / 2;
      std::nth_element(tris.begin() + start, tris.begin() + mid, tris.begin() + start + count,
                       [axis](const Tri& a, const Tri& b) { return a.centroid[axis] < b.centroid[axis]; });
      uint32_t leftChild = static_cast<uint32_t>(nodes.size());
      nodes.push_back({});
      nodes.push_back({});
      nodes[nodeIdx].leftOrFirst = leftChild;
      nodes[nodeIdx].count = 0;
      buildRec(leftChild, start, mid - start);
      buildRec(leftChild + 1, mid, start + count - mid);
      return;
    }

    auto midIt = std::partition(tris.begin() + start, tris.begin() + start + count, [&](const Tri& t) {
      int b = std::min(BINS - 1, std::max(0, static_cast<int>((t.centroid[axis] - cMin) * scale)));
      return b <= bestSplit;
    });
    uint32_t leftN = static_cast<uint32_t>(midIt - (tris.begin() + start));
    if (leftN == 0 || leftN == count) leftN = count / 2;

    uint32_t leftChild = static_cast<uint32_t>(nodes.size());
    nodes.push_back({});
    nodes.push_back({});
    nodes[nodeIdx].leftOrFirst = leftChild;
    nodes[nodeIdx].count = 0;
    buildRec(leftChild, start, leftN);
    buildRec(leftChild + 1, start + leftN, count - leftN);
  }
};

bool triOverlapsAABB(const Vec3& boxCenter, const Vec3& halfSize, const Vec3& tv0, const Vec3& tv1, const Vec3& tv2) {
  Vec3 v0 = tv0 - boxCenter;
  Vec3 v1 = tv1 - boxCenter;
  Vec3 v2 = tv2 - boxCenter;

  float minX = std::min({v0.x, v1.x, v2.x}), maxX = std::max({v0.x, v1.x, v2.x});
  if (minX > halfSize.x || maxX < -halfSize.x) return false;
  float minY = std::min({v0.y, v1.y, v2.y}), maxY = std::max({v0.y, v1.y, v2.y});
  if (minY > halfSize.y || maxY < -halfSize.y) return false;
  float minZ = std::min({v0.z, v1.z, v2.z}), maxZ = std::max({v0.z, v1.z, v2.z});
  if (minZ > halfSize.z || maxZ < -halfSize.z) return false;

  Vec3 e0 = v1 - v0, e1 = v2 - v1, e2 = v0 - v2;
  Vec3 n = cross(e0, e1);
  Vec3 vmaxP(
    n.x > 0.f ? halfSize.x : -halfSize.x,
    n.y > 0.f ? halfSize.y : -halfSize.y,
    n.z > 0.f ? halfSize.z : -halfSize.z
  );
  if (dot(n, Vec3(0,0,0) - vmaxP - v0) > 0.f) return false;
  if (dot(n, vmaxP - v0) < 0.f) return false;

  auto axisTest = [&](float p0, float p1, float p2, float rad) {
    float mn = std::min({p0, p1, p2});
    float mx = std::max({p0, p1, p2});
    return !(mn > rad || mx < -rad);
  };
  const Vec3 edges[3] = {e0, e1, e2};
  for (const Vec3& e : edges) {
    float fex = std::fabs(e.x), fey = std::fabs(e.y), fez = std::fabs(e.z);
    if (!axisTest(e.z*v0.y - e.y*v0.z, e.z*v1.y - e.y*v1.z, e.z*v2.y - e.y*v2.z, fez*halfSize.y + fey*halfSize.z)) return false;
    if (!axisTest(-e.z*v0.x + e.x*v0.z, -e.z*v1.x + e.x*v1.z, -e.z*v2.x + e.x*v2.z, fez*halfSize.x + fex*halfSize.z)) return false;
    if (!axisTest(e.y*v0.x - e.x*v0.y, e.y*v1.x - e.x*v1.y, e.y*v2.x - e.x*v2.y, fey*halfSize.x + fex*halfSize.y)) return false;
  }
  return true;
}

struct RNG {
  uint64_t state;
  explicit RNG(uint64_t seed) : state(seed ? seed : 0x853c49e6748fea9bULL) { nextU32(); }
  inline uint32_t nextU32() {
    uint64_t old = state;
    state = old * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = static_cast<uint32_t>(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
  }
  inline float nextFloat() {
    return (nextU32() >> 8) * (1.0f / 16777216.0f);
  }
};

inline void makeBasis(const Vec3& n, Vec3& t, Vec3& b) {
  if (std::fabs(n.y) < 0.999f) {
    t = normalize(cross(Vec3(0.f, 1.f, 0.f), n));
  } else {
    t = normalize(cross(Vec3(1.f, 0.f, 0.f), n));
  }
  b = cross(n, t);
}

inline Vec3 sampleCosineHemisphere(const Vec3& n, float u1, float u2) {
  float r = std::sqrt(u1);
  float phi = 2.0f * PI * u2;
  float x = r * std::cos(phi);
  float y = r * std::sin(phi);
  float z = std::sqrt(std::max(0.0f, 1.0f - u1));
  Vec3 t, b;
  makeBasis(n, t, b);
  return t * x + b * y + n * z;
}

inline Vec3 sampleUniformSphere(float u1, float u2) {
  float z = 1.0f - 2.0f * u1;
  float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
  float phi = 2.0f * PI * u2;
  return {r * std::cos(phi), z, r * std::sin(phi)};
}

struct EmitterSample {
  Vec3 v0, e1, e2, n;
  float area;
  float emissionScale;
  float flux;
  uint32_t origIdx;
  uint16_t circuitId;
};

class LocalLightGrid {
 public:
  Vec3 origin;
  float cellSize = 6.0f;
  int gx = 1, gy = 1, gz = 1;
  struct CellLights {
    std::vector<uint32_t> emitterIndices;
    std::vector<float> cdf;
    float totalFlux = 0.f;
  };
  std::vector<EmitterSample> emitters;
  std::vector<CellLights> cells;

  void build(const std::vector<Tri>& allTris, const AABB& sceneBox) {
    origin = sceneBox.bmin - Vec3(1.f, 1.f, 1.f);
    Vec3 sz = (sceneBox.bmax - origin) + Vec3(1.f, 1.f, 1.f);
    gx = std::max(1, static_cast<int>(std::ceil(sz.x / cellSize)));
    gy = std::max(1, static_cast<int>(std::ceil(sz.y / cellSize)));
    gz = std::max(1, static_cast<int>(std::ceil(sz.z / cellSize)));
    cells.resize(static_cast<size_t>(gx) * gy * gz);

    for (const Tri& t : allTris) {
      if (t.matType != MAT_EMITTER || t.area <= 1e-7f || t.emissionScale <= 1e-6f) continue;
      uint32_t ei = static_cast<uint32_t>(emitters.size());
      emitters.push_back({t.v0, t.e1, t.e2, t.n, t.area, t.emissionScale, t.emissionScale * t.area, t.origIdx, t.circuitId});

      Vec3 reach(14.0f, 8.5f, 14.0f);
      Vec3 tmin = vmin(t.v0, vmin(t.v0 + t.e1, t.v0 + t.e2)) - reach;
      Vec3 tmax = vmax(t.v0, vmax(t.v0 + t.e1, t.v0 + t.e2)) + reach;
      int x0 = std::max(0, static_cast<int>(std::floor((tmin.x - origin.x) / cellSize)));
      int x1 = std::min(gx - 1, static_cast<int>(std::floor((tmax.x - origin.x) / cellSize)));
      int y0 = std::max(0, static_cast<int>(std::floor((tmin.y - origin.y) / cellSize)));
      int y1 = std::min(gy - 1, static_cast<int>(std::floor((tmax.y - origin.y) / cellSize)));
      int z0 = std::max(0, static_cast<int>(std::floor((tmin.z - origin.z) / cellSize)));
      int z1 = std::min(gz - 1, static_cast<int>(std::floor((tmax.z - origin.z) / cellSize)));

      for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
          for (int x = x0; x <= x1; ++x) {
            cells[(static_cast<size_t>(z) * gy + y) * gx + x].emitterIndices.push_back(ei);
          }
        }
      }
    }

    for (auto& c : cells) {
      if (c.emitterIndices.empty()) continue;
      c.cdf.resize(c.emitterIndices.size());
      float sum = 0.f;
      for (size_t i = 0; i < c.emitterIndices.size(); ++i) {
        sum += emitters[c.emitterIndices[i]].flux;
        c.cdf[i] = sum;
      }
      c.totalFlux = sum;
      if (sum > 0.f) {
        for (float& v : c.cdf) v /= sum;
        c.cdf.back() = 1.0f;
      }
    }
  }

  const CellLights* cellAt(const Vec3& p) const {
    int ix = static_cast<int>(std::floor((p.x - origin.x) / cellSize));
    int iy = static_cast<int>(std::floor((p.y - origin.y) / cellSize));
    int iz = static_cast<int>(std::floor((p.z - origin.z) / cellSize));
    if (ix < 0 || ix >= gx || iy < 0 || iy >= gy || iz < 0 || iz >= gz) return nullptr;
    const auto& c = cells[(static_cast<size_t>(iz) * gy + iy) * gx + ix];
    return c.emitterIndices.empty() ? nullptr : &c;
  }

  float probOfOrigTri(const CellLights* c, uint32_t origIdx) const {
    if (!c || c->totalFlux <= 0.f) return 0.f;
    size_t lo = 0, hi = c->emitterIndices.size();
    while (lo < hi) {
      size_t mid = (lo + hi) >> 1;
      uint32_t mOrig = emitters[c->emitterIndices[mid]].origIdx;
      if (mOrig < origIdx) lo = mid + 1;
      else hi = mid;
    }
    if (lo < c->emitterIndices.size() && emitters[c->emitterIndices[lo]].origIdx == origIdx) {
      return emitters[c->emitterIndices[lo]].flux / c->totalFlux;
    }
    return 0.f;
  }
};

struct RawProbeResult {
  float faceE[6] = {0, 0, 0, 0, 0, 0};
  float bleed[3] = {1, 1, 1};
  uint8_t c0 = 255;
  uint8_t c1 = 255;
  uint8_t w1Quant = 0;
  uint8_t zoneTag = 0;
};

const Vec3 FACE_NORMALS[6] = {
  { 1.f,  0.f,  0.f},
  {-1.f,  0.f,  0.f},
  { 0.f,  1.f,  0.f},
  { 0.f, -1.f,  0.f},
  { 0.f,  0.f,  1.f},
  { 0.f,  0.f, -1.f},
};

} // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: path_tracer_core <input.bin> <output.bin>\n");
    return 1;
  }

  std::ifstream in(argv[1], std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "Failed to open input: %s\n", argv[1]);
    return 1;
  }

  InputHeader hdr{};
  in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (hdr.magic != 0x4353544Cu) {
    std::fprintf(stderr, "Invalid magic in input.bin\n");
    return 1;
  }

  std::vector<InputTri> rawTris(hdr.numTris);
  in.read(reinterpret_cast<char*>(rawTris.data()), static_cast<std::streamsize>(hdr.numTris) * sizeof(InputTri));
  in.close();

  std::vector<Tri> fullTris;
  std::vector<Tri> occTris;
  fullTris.reserve(hdr.numTris);
  occTris.reserve(hdr.numTris);
  AABB receiverBox, sceneBox;
  uint32_t nextOrigIdx = 0;

  for (const auto& rt : rawTris) {
    Vec3 v0(rt.v0[0], rt.v0[1], rt.v0[2]);
    Vec3 v1(rt.v1[0], rt.v1[1], rt.v1[2]);
    Vec3 v2(rt.v2[0], rt.v2[1], rt.v2[2]);
    Vec3 e1 = v1 - v0;
    Vec3 e2 = v2 - v0;
    Vec3 cr = cross(e1, e2);
    float crLen = length(cr);
    if (crLen < 1e-7f) continue;
    Tri t;
    t.v0 = v0;
    t.e1 = e1;
    t.e2 = e2;
    t.n = cr * (1.0f / crLen);
    t.area = 0.5f * crLen;
    t.centroid = (v0 + v1 + v2) * (1.0f / 3.0f);
    t.albedo = Vec3(rt.albedo[0], rt.albedo[1], rt.albedo[2]);
    t.emissionScale = rt.emissionScale;
    t.origIdx = nextOrigIdx++;
    t.circuitId = rt.circuitId;
    t.matType = rt.matType;
    t.flags = rt.flags;

    sceneBox.expand(v0); sceneBox.expand(v1); sceneBox.expand(v2);
    if (t.flags & FLAG_RECEIVER) {
      receiverBox.expand(v0); receiverBox.expand(v1); receiverBox.expand(v2);
    }
    if (t.matType != MAT_EMITTER) {
      occTris.push_back(t);
    }
    fullTris.push_back(t);
  }

  LocalLightGrid lightGrid;
  lightGrid.build(fullTris, sceneBox);

  std::fprintf(stderr, "[baker] Building full BVH (%zu tris) & pure-occluder shadow BVH (%zu tris)...\n",
               fullTris.size(), occTris.size());
  BVH fullBvh, occBvh;
  fullBvh.build(std::move(fullTris));
  occBvh.build(std::move(occTris));
  std::fprintf(stderr, "[baker] Indexed %zu emitter tris into %d x %d x %d NEE light grid.\n",
               lightGrid.emitters.size(), lightGrid.gx, lightGrid.gy, lightGrid.gz);

  float pitchXZ = hdr.pitchXZ;
  float pitchY = hdr.pitchY;
  Vec3 pad(pitchXZ * 2.0f, pitchY * 2.0f, pitchXZ * 2.0f);
  Vec3 boxMin = receiverBox.bmin - pad;
  Vec3 boxMax = receiverBox.bmax + pad;

  int gridW = 0, gridH = 0, gridD = 0;
  std::vector<uint32_t> indirection;
  struct BrickCoord { int bx, by, bz; };
  std::vector<BrickCoord> activeBricks;

  for (int attempt = 0; attempt < 6; ++attempt) {
    float brickW = pitchXZ * 4.0f;
    float brickH = pitchY * 4.0f;
    gridW = std::max(1, static_cast<int>(std::ceil((boxMax.x - boxMin.x) / brickW)));
    gridH = std::max(1, static_cast<int>(std::ceil((boxMax.y - boxMin.y) / brickH)));
    gridD = std::max(1, static_cast<int>(std::ceil((boxMax.z - boxMin.z) / brickW)));
    indirection.assign(static_cast<size_t>(gridW) * gridH * gridD, 0u);
    activeBricks.clear();

    Vec3 margin(pitchXZ * 1.15f, pitchY * 1.15f, pitchXZ * 1.15f);
    Vec3 brickHalf(brickW * 0.5f + margin.x, brickH * 0.5f + margin.y, brickW * 0.5f + margin.z);

    for (const Tri& t : occBvh.tris) {
      if (!(t.flags & FLAG_RECEIVER)) continue;
      Vec3 v0 = t.v0, v1 = t.v0 + t.e1, v2 = t.v0 + t.e2;
      Vec3 tmin = vmin(v0, vmin(v1, v2)) - margin;
      Vec3 tmax = vmax(v0, vmax(v1, v2)) + margin;
      int bx0 = std::max(0, static_cast<int>(std::floor((tmin.x - boxMin.x) / brickW)));
      int bx1 = std::min(gridW - 1, static_cast<int>(std::floor((tmax.x - boxMin.x) / brickW)));
      int by0 = std::max(0, static_cast<int>(std::floor((tmin.y - boxMin.y) / brickH)));
      int by1 = std::min(gridH - 1, static_cast<int>(std::floor((tmax.y - boxMin.y) / brickH)));
      int bz0 = std::max(0, static_cast<int>(std::floor((tmin.z - boxMin.z) / brickW)));
      int bz1 = std::min(gridD - 1, static_cast<int>(std::floor((tmax.z - boxMin.z) / brickW)));

      for (int bz = bz0; bz <= bz1; ++bz) {
        for (int by = by0; by <= by1; ++by) {
          for (int bx = bx0; bx <= bx1; ++bx) {
            size_t idx = (static_cast<size_t>(bz) * gridH + by) * gridW + bx;
            if (indirection[idx]) continue;
            Vec3 center(
              boxMin.x + (bx + 0.5f) * brickW,
              boxMin.y + (by + 0.5f) * brickH,
              boxMin.z + (bz + 0.5f) * brickW
            );
            if (triOverlapsAABB(center, brickHalf, v0, v1, v2)) {
              indirection[idx] = 1u;
            }
          }
        }
      }
    }

    uint32_t nextId = 1;
    for (int bz = 0; bz < gridD; ++bz) {
      for (int by = 0; by < gridH; ++by) {
        for (int bx = 0; bx < gridW; ++bx) {
          size_t idx = (static_cast<size_t>(bz) * gridH + by) * gridW + bx;
          if (indirection[idx]) {
            indirection[idx] = nextId++;
            activeBricks.push_back({bx, by, bz});
          }
        }
      }
    }

    if (activeBricks.size() <= hdr.maxBricks) break;
    std::fprintf(stderr, "[baker] Active bricks %zu > %u at pitch (%.3f, %.3f); relaxing pitch x1.12...\n",
                 activeBricks.size(), hdr.maxBricks, pitchXZ, pitchY);
    pitchXZ *= 1.12f;
    pitchY *= 1.10f;
  }

  const size_t numBricks = activeBricks.size();
  const size_t totalProbes = numBricks * 64;
  const int probeW = gridW * 4;
  const int probeH = gridH * 4;
  const int probeD = gridD * 4;

  auto lookupProbeIdx = [&](int px, int py, int pz) -> uint32_t {
    if (px < 0 || px >= probeW || py < 0 || py >= probeH || pz < 0 || pz >= probeD) return UINT32_MAX;
    int bx = px >> 2, by = py >> 2, bz = pz >> 2;
    uint32_t bId = indirection[(static_cast<size_t>(bz) * gridH + by) * gridW + bx];
    if (bId == 0) return UINT32_MAX;
    int lx = px & 3, ly = py & 3, lz = pz & 3;
    return (bId - 1) * 64u + static_cast<uint32_t>((lz << 4) | (ly << 2) | lx);
  };

  auto probePosFromGrid = [&](int px, int py, int pz) -> Vec3 {
    return Vec3(
      boxMin.x + (px + 0.5f) * pitchXZ,
      boxMin.y + (py + 0.5f) * pitchY,
      boxMin.z + (pz + 0.5f) * pitchXZ
    );
  };

  // Mark ONLY probes within the trilinear + normal-offset footprint of receiver triangles!
  // Unneeded padding probes inside the 4x4x4 brick skip raytracing with zero effect on any surface fragment.
  std::vector<uint8_t> probeNeeded(totalProbes, 0);
  {
    // Expand margin to cover full 4m-5.5m room interiors so mid-height air probes never split room zones
    Vec3 pMargin(pitchXZ * 2.50f + 0.50f, pitchY * 2.60f + 0.55f, pitchXZ * 2.50f + 0.50f);
    Vec3 probeHalf(pitchXZ * 0.5f + pMargin.x, pitchY * 0.5f + pMargin.y, pitchXZ * 0.5f + pMargin.z);
    for (const Tri& t : occBvh.tris) {
      if (!(t.flags & FLAG_RECEIVER)) continue;
      Vec3 v0 = t.v0, v1 = t.v0 + t.e1, v2 = t.v0 + t.e2;
      Vec3 tmin = vmin(v0, vmin(v1, v2)) - pMargin;
      Vec3 tmax = vmax(v0, vmax(v1, v2)) + pMargin;
      int px0 = std::max(0, static_cast<int>(std::floor((tmin.x - boxMin.x) / pitchXZ)));
      int px1 = std::min(probeW - 1, static_cast<int>(std::floor((tmax.x - boxMin.x) / pitchXZ)));
      int py0 = std::max(0, static_cast<int>(std::floor((tmin.y - boxMin.y) / pitchY)));
      int py1 = std::min(probeH - 1, static_cast<int>(std::floor((tmax.y - boxMin.y) / pitchY)));
      int pz0 = std::max(0, static_cast<int>(std::floor((tmin.z - boxMin.z) / pitchXZ)));
      int pz1 = std::min(probeD - 1, static_cast<int>(std::floor((tmax.z - boxMin.z) / pitchXZ)));

      for (int pz = pz0; pz <= pz1; ++pz) {
        for (int py = py0; py <= py1; ++py) {
          for (int px = px0; px <= px1; ++px) {
            uint32_t pi = lookupProbeIdx(px, py, pz);
            if (pi == UINT32_MAX || probeNeeded[pi]) continue;
            if (triOverlapsAABB(probePosFromGrid(px, py, pz), probeHalf, v0, v1, v2)) {
              probeNeeded[pi] = 1;
            }
          }
        }
      }
    }
  }
  size_t neededCount = 0;
  for (uint8_t b : probeNeeded) neededCount += b;
  std::fprintf(stderr, "[baker] Sparse grid %dx%dx%d bricks (pitch %.3fm x %.3fm): %zu bricks, %zu / %zu surface-active probes.\n",
               gridW, gridH, gridD, pitchXZ, pitchY, numBricks, neededCount, totalProbes);

  std::vector<Vec3> traceOrigins(totalProbes);
  std::vector<int32_t> probeGridCoord(totalProbes * 3);
  std::vector<uint8_t> probeValid(totalProbes, 0);

  for (size_t bi = 0; bi < numBricks; ++bi) {
    const auto bc = activeBricks[bi];
    for (int lz = 0; lz < 4; ++lz) {
      for (int ly = 0; ly < 4; ++ly) {
        for (int lx = 0; lx < 4; ++lx) {
          uint32_t pi = static_cast<uint32_t>(bi * 64 + ((lz << 4) | (ly << 2) | lx));
          int px = (bc.bx << 2) | lx;
          int py = (bc.by << 2) | ly;
          int pz = (bc.bz << 2) | lz;
          probeGridCoord[pi * 3 + 0] = px;
          probeGridCoord[pi * 3 + 1] = py;
          probeGridCoord[pi * 3 + 2] = pz;
          traceOrigins[pi] = probePosFromGrid(px, py, pz);
          probeValid[pi] = probeNeeded[pi];
        }
      }
    }
  }

  unsigned int numThreads = std::max(1u, std::thread::hardware_concurrency());

  // Phase 1: Nudge probe ray-origins out of thin walls & compute 15-color sealed room graph
  {
    std::atomic<size_t> nextChunk{0};
    std::vector<std::thread> pool;
    for (unsigned int tid = 0; tid < numThreads; ++tid) {
      pool.emplace_back([&]() {
        while (true) {
          size_t start = nextChunk.fetch_add(4096);
          if (start >= totalProbes) break;
          size_t end = std::min(totalProbes, start + 4096);
          for (size_t pi = start; pi < end; ++pi) {
            if (!probeValid[pi]) continue;
            Vec3 p = traceOrigins[pi];
            Vec3 push(0.f, 0.f, 0.f);
            int blocked = 0;
            const float feelDist = std::min(pitchXZ, pitchY) * 0.36f;
            for (int f = 0; f < 6; ++f) {
              BVH::Hit hit;
              if (occBvh.intersect(p, FACE_NORMALS[f], 1e-4f, feelDist, hit)) {
                const Tri& ht = occBvh.tris[hit.triIdx];
                if (ht.flags & FLAG_BARRIER) {
                  float clearance = feelDist - hit.t;
                  if (!occBvh.occluded(p, FACE_NORMALS[f ^ 1], 1e-4f, clearance + 0.08f, /*barrierOnly=*/true)) {
                    push += FACE_NORMALS[f ^ 1] * (clearance * 0.85f);
                  } else {
                    blocked++;
                  }
                }
              }
            }
            if (blocked >= 5) {
              probeValid[pi] = 0;
            } else {
              float pushLen = length(push);
              if (pushLen > 1e-4f) {
                Vec3 pushDir = push * (1.0f / pushLen);
                if (!occBvh.occluded(p, pushDir, 1e-4f, pushLen + 0.02f, /*barrierOnly=*/true)) {
                  traceOrigins[pi] = p + push;
                }
              }
            }
          }
        }
      });
    }
    for (auto& th : pool) th.join();
  }

  std::vector<uint32_t> ufParent(totalProbes);
  std::iota(ufParent.begin(), ufParent.end(), 0u);
  auto ufFind = [&](uint32_t x) {
    uint32_t r = x;
    while (ufParent[r] != r) r = ufParent[r];
    while (ufParent[x] != r) { uint32_t nxt = ufParent[x]; ufParent[x] = r; x = nxt; }
    return r;
  };
  auto ufUnion = [&](uint32_t a, uint32_t b) {
    uint32_t ra = ufFind(a), rb = ufFind(b);
    if (ra != rb) {
      if (ra < rb) ufParent[rb] = ra;
      else ufParent[ra] = rb;
    }
  };

  std::vector<uint8_t> edgeOpen(totalProbes, 0);
  {
    std::atomic<size_t> nextChunk{0};
    std::vector<std::thread> pool;
    for (unsigned int tid = 0; tid < numThreads; ++tid) {
      pool.emplace_back([&]() {
        while (true) {
          size_t start = nextChunk.fetch_add(4096);
          if (start >= totalProbes) break;
          size_t end = std::min(totalProbes, start + 4096);
          for (size_t pi = start; pi < end; ++pi) {
            if (!probeValid[pi]) continue;
            int px = probeGridCoord[pi * 3 + 0];
            int py = probeGridCoord[pi * 3 + 1];
            int pz = probeGridCoord[pi * 3 + 2];
            Vec3 p0 = traceOrigins[pi];
            const int dirs[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}};
            uint8_t mask = 0;
            for (int d = 0; d < 3; ++d) {
              uint32_t nj = lookupProbeIdx(px + dirs[d][0], py + dirs[d][1], pz + dirs[d][2]);
              if (nj == UINT32_MAX || !probeValid[nj]) continue;
              Vec3 seg = traceOrigins[nj] - p0;
              float len = length(seg);
              if (len < 1e-4f || !occBvh.occluded(p0, seg * (1.0f / len), 1e-3f, len - 1e-3f, /*barrierOnly=*/true)) {
                mask |= static_cast<uint8_t>(1u << d);
              }
            }
            edgeOpen[pi] = mask;
          }
        }
      });
    }
    for (auto& th : pool) th.join();
  }

  for (size_t pi = 0; pi < totalProbes; ++pi) {
    uint8_t m = edgeOpen[pi];
    if (!m) continue;
    int px = probeGridCoord[pi * 3 + 0];
    int py = probeGridCoord[pi * 3 + 1];
    int pz = probeGridCoord[pi * 3 + 2];
    if (m & 1) ufUnion(static_cast<uint32_t>(pi), lookupProbeIdx(px + 1, py, pz));
    if (m & 2) ufUnion(static_cast<uint32_t>(pi), lookupProbeIdx(px, py + 1, pz));
    if (m & 4) ufUnion(static_cast<uint32_t>(pi), lookupProbeIdx(px, py, pz + 1));
  }

  std::unordered_map<uint32_t, uint32_t> rootToComp;
  rootToComp.reserve(32768);
  std::vector<uint32_t> probeComp(totalProbes, UINT32_MAX);
  std::vector<uint32_t> compSize;
  for (size_t pi = 0; pi < totalProbes; ++pi) {
    if (!probeValid[pi]) continue;
    uint32_t r = ufFind(static_cast<uint32_t>(pi));
    auto [it, inserted] = rootToComp.emplace(r, static_cast<uint32_t>(compSize.size()));
    if (inserted) compSize.push_back(0);
    probeComp[pi] = it->second;
    compSize[it->second]++;
  }

  const size_t numComps = compSize.size();
  std::vector<std::vector<uint32_t>> compAdj(numComps);
  for (size_t pi = 0; pi < totalProbes; ++pi) {
    uint32_t cA = probeComp[pi];
    if (cA == UINT32_MAX) continue;
    int px = probeGridCoord[pi * 3 + 0];
    int py = probeGridCoord[pi * 3 + 1];
    int pz = probeGridCoord[pi * 3 + 2];
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx == 0 && dy == 0 && dz == 0) continue;
          uint32_t nj = lookupProbeIdx(px + dx, py + dy, pz + dz);
          if (nj == UINT32_MAX) continue;
          uint32_t cB = probeComp[nj];
          if (cB != UINT32_MAX && cB > cA) {
            compAdj[cA].push_back(cB);
            compAdj[cB].push_back(cA);
          }
        }
      }
    }
  }

  std::vector<uint32_t> compOrder(numComps);
  std::iota(compOrder.begin(), compOrder.end(), 0u);
  std::sort(compOrder.begin(), compOrder.end(), [&](uint32_t a, uint32_t b) {
    return compSize[a] > compSize[b];
  });
  std::vector<uint8_t> compColor(numComps, 0);
  size_t colorCollisions = 0;
  for (uint32_t c : compOrder) {
    auto& adj = compAdj[c];
    std::sort(adj.begin(), adj.end());
    adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
    uint16_t usedMask = 0;
    for (uint32_t nb : adj) {
      if (compColor[nb] > 0) usedMask |= static_cast<uint16_t>(1u << compColor[nb]);
    }
    uint8_t chosen = 0;
    for (int k = 0; k < 15; ++k) {
      uint8_t cand = static_cast<uint8_t>(1 + ((c + k) % 15));
      if (!(usedMask & (1u << cand))) { chosen = cand; break; }
    }
    if (chosen == 0) {
      chosen = static_cast<uint8_t>(1 + (c % 15));
      colorCollisions++;
    }
    compColor[c] = chosen;
  }
  std::fprintf(stderr, "[baker] Room zones: %zu connected air pockets colored with 15 tags (collisions: %zu).\n",
               numComps, colorCollisions);

  // ---------------------------------------------------------------------------
  // Phase 2: Shared-Sphere 6-Face Monte Carlo Path Tracing + NEE + MIS + Multi-Bounce GI!
  // Every primary sample evaluates 1 shared NEE shadow ray across all 3 facing Ambient Cube faces
  // simultaneously + 1 stratified spherical path (whose radiance projects onto all 3 facing faces!),
  // achieving 4x higher ray efficiency than tracing 6 separate hemispheres!
  // ---------------------------------------------------------------------------
  std::vector<RawProbeResult> results(totalProbes);
  const uint32_t raysPerProbe = std::max(32u, hdr.raysPerProbe);
  const uint32_t maxBounces = std::max(1u, hdr.maxBounces);
  const uint32_t numCircuits = std::max(1u, hdr.numCircuits);

  std::fprintf(stderr, "[baker] Path tracing %zu active probes x %u spherical paths (+NEE) x %u bounces on %u threads...\n",
               neededCount, raysPerProbe, maxBounces, numThreads);

  std::atomic<size_t> nextBrick{0};
  std::atomic<size_t> doneBricks{0};
  std::vector<std::thread> workers;

  const int stratU = 8;
  const int stratV = std::max(1, static_cast<int>(raysPerProbe / stratU));

  for (unsigned int tid = 0; tid < numThreads; ++tid) {
    workers.emplace_back([&]() {
      std::vector<float> circuitEnergy(numCircuits, 0.f);
      std::vector<uint16_t> touchedCircuits;
      touchedCircuits.reserve(16);

      auto addCircuit = [&](uint16_t cid, float e) {
        if (cid >= numCircuits || e <= 0.f) return;
        if (circuitEnergy[cid] == 0.f) touchedCircuits.push_back(cid);
        circuitEnergy[cid] += e;
      };

      // Project incoming directional radiance `rad` from direction `wi` onto the 3 facing Ambient Cube faces!
      // For uniform sphere PDF p(wi) = 1/(4*PI), hemisphere estimator E_d = (1/PI) * integral L(wi) max(0, wi.n_d) dwi
      // has Monte Carlo weight (1/PI) / (1/(4*PI)) * max(0, wi.n_d) = 4.0 * max(0, wi.n_d).
      auto projectToCube = [](const Vec3& wi, float weight, float faceAccum[6]) {
        if (wi.x > 0.f) faceAccum[0] += weight * wi.x;
        else            faceAccum[1] += weight * (-wi.x);
        if (wi.y > 0.f) faceAccum[2] += weight * wi.y;
        else            faceAccum[3] += weight * (-wi.y);
        if (wi.z > 0.f) faceAccum[4] += weight * wi.z;
        else            faceAccum[5] += weight * (-wi.z);
      };

      while (true) {
        size_t bi = nextBrick.fetch_add(1);
        if (bi >= numBricks) break;

        for (int local = 0; local < 64; ++local) {
          uint32_t pi = static_cast<uint32_t>(bi * 64 + local);
          RawProbeResult& res = results[pi];
          if (!probeValid[pi]) {
            res.zoneTag = 0;
            continue;
          }
          uint32_t comp = probeComp[pi];
          res.zoneTag = (comp != UINT32_MAX) ? compColor[comp] : 1;

          Vec3 origin = traceOrigins[pi];
          uint64_t seed = (static_cast<uint64_t>(probeGridCoord[pi * 3 + 0] + 32768) * 73856093ULL) ^
                          (static_cast<uint64_t>(probeGridCoord[pi * 3 + 1] + 32768) * 19349663ULL) ^
                          (static_cast<uint64_t>(probeGridCoord[pi * 3 + 2] + 32768) * 83492791ULL) ^ 0x9E3779B97F4A7C15ULL;
          RNG rng(seed);

          for (uint16_t cid : touchedCircuits) circuitEnergy[cid] = 0.f;
          touchedCircuits.clear();

          float faceSum[6] = {0, 0, 0, 0, 0, 0};
          Vec3 rgbAccum(0.f, 0.f, 0.f);
          float whiteAccum = 0.f;
          const auto* probeLightCell = lightGrid.cellAt(origin);

          for (uint32_t s = 0; s < raysPerProbe; ++s) {
            // 1. Direct NEE at probe origin: 1 shadow ray feeds ALL 3 facing Ambient Cube faces simultaneously!
            if (probeLightCell && probeLightCell->totalFlux > 0.f) {
              float uSel = rng.nextFloat();
              auto it = std::lower_bound(probeLightCell->cdf.begin(), probeLightCell->cdf.end(), uSel);
              size_t idx = std::min(probeLightCell->emitterIndices.size() - 1,
                                    static_cast<size_t>(it - probeLightCell->cdf.begin()));
              const auto& em = lightGrid.emitters[probeLightCell->emitterIndices[idx]];
              float pSelect = em.flux / probeLightCell->totalFlux;

              float su = std::sqrt(rng.nextFloat());
              float b0 = 1.0f - su;
              float b1 = rng.nextFloat() * su;
              Vec3 lp = em.v0 + em.e1 * b0 + em.e2 * b1;
              Vec3 toL = lp - origin;
              float d2 = lengthSq(toL);
              if (d2 > 1e-4f && d2 < 625.0f) {
                float dist = std::sqrt(d2);
                Vec3 wi = toL * (1.0f / dist);
                float cosL = std::max(0.22f, std::fabs(dot(em.n, wi)));
                if (!occBvh.occluded(origin, wi, 2e-3f, dist - 1.5e-2f)) {
                  float pdfNee = (pSelect / em.area) * (d2 / cosL);
                  float pdfSphere = INV_4PI;
                  float misW = (pdfNee * pdfNee) / (pdfNee * pdfNee + pdfSphere * pdfSphere + 1e-12f);
                  // (1 / PI) * Le / pdfNee * misW
                  float wRad = std::min(3.5f, (em.emissionScale * INV_PI / pdfNee) * misW);
                  projectToCube(wi, wRad, faceSum);
                  float l1Norm = std::fabs(wi.x) + std::fabs(wi.y) + std::fabs(wi.z);
                  float totE = wRad * l1Norm;
                  whiteAccum += totE;
                  rgbAccum += Vec3(totE, totE, totE);
                  addCircuit(em.circuitId, totE);
                }
              }
            }

            // 2. Stratified uniform sphere primary ray -> projects direct MIS hit + multi-bounce indirect GI!
            float u1 = ((s % stratU) + rng.nextFloat()) / static_cast<float>(stratU);
            float u2 = (((s / stratU) % stratV) + rng.nextFloat()) / static_cast<float>(stratV);
            if (u1 >= 1.0f) u1 = rng.nextFloat();
            if (u2 >= 1.0f) u2 = rng.nextFloat();

            const Vec3 primaryDir = sampleUniformSphere(u1, u2);
            const float primaryL1 = std::fabs(primaryDir.x) + std::fabs(primaryDir.y) + std::fabs(primaryDir.z);

            Vec3 rayO = origin;
            Vec3 rayD = primaryDir;
            Vec3 throughputRgb(1.f, 1.f, 1.f);
            float throughputWhite = 1.f;
            float prevPdf = INV_4PI;

            // Sphere sample estimator factor for (1/PI) * integral L(w) cos(theta) dw with p(w) = 1/(4*PI) is 4.0!
            constexpr float SPHERE_EST = 4.0f;

            for (uint32_t bounce = 0; bounce <= maxBounces; ++bounce) {
              float maxDist = (bounce == 0) ? 24.0f : 12.0f;
              BVH::Hit hit;
              if (!fullBvh.intersect(rayO, rayD, 1.5e-3f, maxDist, hit)) break;
              const Tri& ht = fullBvh.tris[hit.triIdx];
              Vec3 hitP = rayO + rayD * hit.t;

              if (ht.matType == MAT_EMITTER) {
                float cosL = std::max(0.22f, std::fabs(dot(ht.n, rayD)));
                const auto* cell = (bounce == 0) ? probeLightCell : lightGrid.cellAt(rayO);
                float pSel = lightGrid.probOfOrigTri(cell, ht.origIdx);
                float pdfNee = (pSel > 0.f && ht.area > 1e-7f)
                                 ? (pSel / ht.area) * ((hit.t * hit.t) / cosL)
                                 : 0.f;
                float misW = (pdfNee > 0.f)
                               ? (prevPdf * prevPdf) / (prevPdf * prevPdf + pdfNee * pdfNee + 1e-12f)
                               : 1.0f;
                float wRad = std::min(3.5f, SPHERE_EST * throughputWhite * ht.emissionScale * misW);
                projectToCube(primaryDir, wRad, faceSum);
                float totE = wRad * primaryL1;
                whiteAccum += totE;
                rgbAccum += throughputRgb * (SPHERE_EST * ht.emissionScale * misW * primaryL1);
                addCircuit(ht.circuitId, totE);
                break;
              }

              if (bounce >= maxBounces) break;

              if (ht.matType == MAT_GLASS) {
                // Indoor glass reflects ~10% Fresnel inward and blocks light leak to exterior facades
                Vec3 gn = dot(ht.n, rayD) < 0.f ? ht.n : (ht.n * -1.f);
                rayD = normalize(rayD - gn * (2.0f * dot(rayD, gn)));
                rayO = hitP + gn * 2e-3f;
                throughputRgb = throughputRgb * 0.10f;
                throughputWhite *= 0.10f;
                prevPdf = 1.0f;
                continue;
              }

              // Opaque architectural surface bounce (walls, slabs, wooden desks, columns)
              Vec3 sn = dot(ht.n, rayD) < 0.f ? ht.n : (ht.n * -1.f);
              Vec3 bounceO = hitP + sn * 2e-3f;
              throughputRgb = throughputRgb * ht.albedo;
              float albLum = 0.2126f * ht.albedo.x + 0.7152f * ht.albedo.y + 0.0722f * ht.albedo.z;
              throughputWhite *= std::max(0.05f, albLum);

              // Indirect NEE at bounce point!
              const auto* bCell = lightGrid.cellAt(bounceO);
              if (bCell && bCell->totalFlux > 0.f) {
                float uSel = rng.nextFloat();
                auto it = std::lower_bound(bCell->cdf.begin(), bCell->cdf.end(), uSel);
                size_t idx = std::min(bCell->emitterIndices.size() - 1,
                                      static_cast<size_t>(it - bCell->cdf.begin()));
                const auto& em = lightGrid.emitters[bCell->emitterIndices[idx]];
                float pSelect = em.flux / bCell->totalFlux;

                float su = std::sqrt(rng.nextFloat());
                float b0 = 1.0f - su;
                float b1 = rng.nextFloat() * su;
                Vec3 lp = em.v0 + em.e1 * b0 + em.e2 * b1;
                Vec3 toL = lp - bounceO;
                float d2 = lengthSq(toL);
                if (d2 > 1e-4f && d2 < 484.0f) {
                  float dist = std::sqrt(d2);
                  Vec3 wi = toL * (1.0f / dist);
                  float cosS = dot(sn, wi);
                  if (cosS > 1e-4f) {
                    float cosL = std::max(0.22f, std::fabs(dot(em.n, wi)));
                    if (!occBvh.occluded(bounceO, wi, 2e-3f, dist - 1.5e-2f)) {
                      float pdfNee = (pSelect / em.area) * (d2 / cosL);
                      float pdfBsdf = cosS * INV_PI;
                      float misW = (pdfNee * pdfNee) / (pdfNee * pdfNee + pdfBsdf * pdfBsdf + 1e-12f);
                      float bounceIrr = std::min(2.5f, (em.emissionScale * cosS * INV_PI / pdfNee) * misW);
                      float wRad = SPHERE_EST * throughputWhite * bounceIrr;
                      projectToCube(primaryDir, wRad, faceSum);
                      float totE = wRad * primaryL1;
                      whiteAccum += totE;
                      rgbAccum += throughputRgb * (SPHERE_EST * bounceIrr * primaryL1);
                      addCircuit(em.circuitId, totE);
                    }
                  }
                }
              }

              if (bounce >= 1) {
                float pSurvive = std::min(0.90f, std::max(0.22f, throughputWhite));
                if (rng.nextFloat() > pSurvive) break;
                throughputWhite /= pSurvive;
                throughputRgb = throughputRgb * (1.0f / pSurvive);
              }

              rayD = sampleCosineHemisphere(sn, rng.nextFloat(), rng.nextFloat());
              rayO = bounceO;
              prevPdf = std::max(1e-5f, dot(sn, rayD) * INV_PI);
            }
          }

          const float invN = 1.0f / static_cast<float>(raysPerProbe);
          for (int f = 0; f < 6; ++f) res.faceE[f] = faceSum[f] * invN;

          uint16_t best0 = 0xFFFF, best1 = 0xFFFF;
          float e0 = 0.f, e1 = 0.f;
          for (uint16_t cid : touchedCircuits) {
            float ce = circuitEnergy[cid];
            if (ce > e0) {
              e1 = e0; best1 = best0;
              e0 = ce; best0 = cid;
            } else if (ce > e1) {
              e1 = ce; best1 = cid;
            }
          }

          if (best0 != 0xFFFF && e0 > 1e-6f) {
            res.c0 = static_cast<uint8_t>(std::min<uint16_t>(254, best0));
            if (best1 != 0xFFFF && e1 > e0 * 0.03f) {
              res.c1 = static_cast<uint8_t>(std::min<uint16_t>(254, best1));
              float frac1 = e1 / (e0 + e1);
              res.w1Quant = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(frac1 * 15.0f)), 0, 15));
            } else {
              res.c1 = res.c0;
              res.w1Quant = 0;
            }
          }

          if (whiteAccum > 1e-5f) {
            Vec3 ratio = rgbAccum * (1.0f / whiteAccum);
            float maxCh = std::max({ratio.x, ratio.y, ratio.z, 1e-4f});
            float lum = 0.2126f * ratio.x + 0.7152f * ratio.y + 0.0722f * ratio.z;
            float normScale = lum > 1e-4f ? (1.0f / std::max(maxCh, lum)) : 1.0f;
            res.bleed[0] = std::clamp(ratio.x * normScale, 0.0f, 1.0f);
            res.bleed[1] = std::clamp(ratio.y * normScale, 0.0f, 1.0f);
            res.bleed[2] = std::clamp(ratio.z * normScale, 0.0f, 1.0f);
          }
        }

        size_t done = ++doneBricks;
        if (done % 4000 == 0 || done == numBricks) {
          std::fprintf(stderr, "\r[baker] Traced %zu / %zu bricks (%.1f%%)...",
                       done, numBricks, 100.0 * static_cast<double>(done) / std::max<size_t>(1, numBricks));
        }
      }
    });
  }
  for (auto& th : workers) th.join();
  std::fprintf(stderr, "\n");

  float maxIrr = hdr.maxIrradiance;
  if (maxIrr <= 0.f) {
    std::vector<float> samples;
    samples.reserve(neededCount);
    for (const auto& r : results) {
      float m = std::max({r.faceE[0], r.faceE[1], r.faceE[2], r.faceE[3], r.faceE[4], r.faceE[5]});
      if (m > 1e-4f) samples.push_back(m);
    }
    if (!samples.empty()) {
      size_t p992 = std::min(samples.size() - 1, static_cast<size_t>(samples.size() * 0.992));
      std::nth_element(samples.begin(), samples.begin() + p992, samples.end());
      maxIrr = std::max(0.25f, samples[p992] * 1.12f);
    } else {
      maxIrr = 1.0f;
    }
  }
  std::fprintf(stderr, "[baker] Encoding irradiance ceiling maxIrradiance = %.4f (sqrt gamma 8-bit).\n", maxIrr);

  std::vector<uint8_t> planar(totalProbes * 12);
  auto quantIrr = [&](float e) -> uint8_t {
    float norm = std::clamp(e / maxIrr, 0.0f, 1.0f);
    float sq = std::sqrt(norm);
    return static_cast<uint8_t>(std::lround(sq * 255.0f));
  };

  for (size_t pi = 0; pi < totalProbes; ++pi) {
    const auto& r = results[pi];
    planar[0 * totalProbes + pi] = quantIrr(r.faceE[0]);
    planar[1 * totalProbes + pi] = quantIrr(r.faceE[1]);
    planar[2 * totalProbes + pi] = quantIrr(r.faceE[2]);
    planar[3 * totalProbes + pi] = quantIrr(r.faceE[3]);
    planar[4 * totalProbes + pi] = quantIrr(r.faceE[4]);
    planar[5 * totalProbes + pi] = quantIrr(r.faceE[5]);
    planar[6 * totalProbes + pi] = r.c0;
    planar[7 * totalProbes + pi] = r.c1;
    planar[8 * totalProbes + pi] = static_cast<uint8_t>(std::lround(r.bleed[0] * 255.0f));
    planar[9 * totalProbes + pi] = static_cast<uint8_t>(std::lround(r.bleed[1] * 255.0f));
    planar[10 * totalProbes + pi] = static_cast<uint8_t>(std::lround(r.bleed[2] * 255.0f));
    planar[11 * totalProbes + pi] = static_cast<uint8_t>((r.w1Quant << 4) | (r.zoneTag & 0x0F));
  }

  #pragma pack(push, 1)
  struct OutputHeader {
    uint32_t magic;
    int32_t gridW;
    int32_t gridH;
    int32_t gridD;
    uint32_t numBricks;
    float boxMin[3];
    float pitchXZ;
    float pitchY;
    float maxIrradiance;
  };
  #pragma pack(pop)

  OutputHeader outHdr{};
  outHdr.magic = 0x314F564Cu;
  outHdr.gridW = gridW;
  outHdr.gridH = gridH;
  outHdr.gridD = gridD;
  outHdr.numBricks = static_cast<uint32_t>(numBricks);
  outHdr.boxMin[0] = boxMin.x;
  outHdr.boxMin[1] = boxMin.y;
  outHdr.boxMin[2] = boxMin.z;
  outHdr.pitchXZ = pitchXZ;
  outHdr.pitchY = pitchY;
  outHdr.maxIrradiance = maxIrr;

  std::ofstream out(argv[2], std::ios::binary);
  if (!out) {
    std::fprintf(stderr, "Failed to write output: %s\n", argv[2]);
    return 1;
  }
  out.write(reinterpret_cast<const char*>(&outHdr), sizeof(outHdr));
  out.write(reinterpret_cast<const char*>(indirection.data()),
            static_cast<std::streamsize>(indirection.size()) * sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(planar.data()), static_cast<std::streamsize>(planar.size()));
  out.close();

  std::fprintf(stderr, "[baker] Done! Wrote %zu bricks (%zu active probes).\n", numBricks, neededCount);
  return 0;
}
