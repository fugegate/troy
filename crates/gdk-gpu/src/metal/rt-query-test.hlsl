// A ray query against a top-level structure (src/metal/rt.rs, the query
// tests): heap slot 0 the structure, slot 1 the rays, slot 2 the results.
// Thread i reads ray i (48 bytes: origin, t min, direction, t max, ray flags,
// instance mask, whether it commits candidates) and writes result i (48
// bytes: hit, t, instance id, hit-group contribution, instance index,
// geometry, triangle, front face, barycentrics, candidates seen).
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED)")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[0];
    ByteAddressBuffer rays = ResourceDescriptorHeap[1];
    RWByteAddressBuffer hits = ResourceDescriptorHeap[2];
    uint at = id.x * 48;
    RayDesc ray;
    ray.Origin = asfloat(rays.Load3(at));
    ray.TMin = asfloat(rays.Load(at + 12));
    ray.Direction = asfloat(rays.Load3(at + 16));
    ray.TMax = asfloat(rays.Load(at + 28));
    uint flags = rays.Load(at + 32);
    uint mask = rays.Load(at + 36);
    uint commits = rays.Load(at + 40);

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(scene, flags, mask, ray);
    uint seen = 0;
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            seen++;
            if (commits != 0)
                q.CommitNonOpaqueTriangleHit();
        }
    }
    bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    float2 bary = hit ? q.CommittedTriangleBarycentrics() : float2(0, 0);
    hits.Store4(at, uint4(hit ? 1 : 0, asuint(hit ? q.CommittedRayT() : -1.0), hit ? q.CommittedInstanceID() : 0,
                          hit ? q.CommittedInstanceContributionToHitGroupIndex() : 0));
    hits.Store4(at + 16, uint4(hit ? q.CommittedInstanceIndex() : 0, hit ? q.CommittedGeometryIndex() : 0,
                               hit ? q.CommittedPrimitiveIndex() : 0, hit && q.CommittedTriangleFrontFace() ? 1 : 0));
    hits.Store4(at + 32, uint4(asuint(bary.x), asuint(bary.y), seen, 0));
}
