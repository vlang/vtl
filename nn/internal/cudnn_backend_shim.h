/* Minimal prototypes for the cuDNN 9 graph (backend) API used by layer_norm_cudnn_d_cuda.v and cudnn_norm_pool_d_cuda.v.
 *
 * Including <cudnn_graph.h> conflicts with the CUDA runtime declarations that vsl.cuda emits,
 * and V does not emit prototypes for `fn C.` declarations, so GCC 14+ rejects the calls as
 * implicit declarations. These signatures match cudnn_graph_v9.h (cuDNN 9.28): enum
 * parameters and cudnnStatus_t are passed and returned as int, and opaque descriptors and
 * handles as void*, which is ABI-identical. The block is skipped if the real header is
 * already included. */
#ifndef VTL_CUDNN_BACKEND_SHIM_H
#define VTL_CUDNN_BACKEND_SHIM_H
#ifndef CUDNN_GRAPH_H_
#include <stddef.h>
#include <stdint.h>
int cudnnBackendCreateDescriptor(int descriptorType, void **descriptor);
int cudnnBackendDestroyDescriptor(void *descriptor);
int cudnnBackendFinalize(void *descriptor);
int cudnnBackendSetAttribute(void *descriptor, int attributeName, int attributeType,
                             int64_t elementCount, const void *arrayOfElements);
int cudnnBackendGetAttribute(void *descriptor, int attributeName, int attributeType,
                             int64_t requestedElementCount, int64_t *elementCount,
                             void *arrayOfElements);
int cudnnBackendExecute(void *handle, void *executionPlan, void *variantPack);

/* Legacy cuDNN ops used by cudnn_norm_pool_d_cuda.v (cudnn_ops_v9.h). */
int cudnnDeriveBNTensorDescriptor(void *derivedBnDesc, void *xDesc, int mode);
int cudnnGetBatchNormalizationBackwardExWorkspaceSize(
    void *handle, int mode, int bnOps, void *xDesc, void *yDesc, void *dyDesc, void *dzDesc,
    void *dxDesc, void *dBnScaleBiasDesc, void *activationDesc, size_t *sizeInBytes);
int cudnnBatchNormalizationBackwardEx(
    void *handle, int mode, int bnOps, const void *alphaDataDiff, const void *betaDataDiff,
    const void *alphaParamDiff, const void *betaParamDiff, void *xDesc, const void *xData,
    void *yDesc, const void *yData, void *dyDesc, const void *dyData, void *dzDesc, void *dzData,
    void *dxDesc, void *dxData, void *dBnScaleBiasDesc, const void *bnScaleData,
    const void *bnBiasData, void *dBnScaleData, void *dBnBiasData, double epsilon,
    const void *savedMean, const void *savedInvVariance, void *activationDesc, void *workspace,
    size_t workSpaceSizeInBytes, void *reserveSpace, size_t reserveSpaceSizeInBytes);
int cudnnCreatePoolingDescriptor(void **poolingDesc);
int cudnnSetPooling2dDescriptor(void *poolingDesc, int mode, int maxpoolingNanOpt,
                                int windowHeight, int windowWidth, int verticalPadding,
                                int horizontalPadding, int verticalStride, int horizontalStride);
int cudnnDestroyPoolingDescriptor(void *poolingDesc);
int cudnnPoolingBackward(void *handle, void *poolingDesc, const void *alpha, void *yDesc,
                         const void *y, void *dyDesc, const void *dy, void *xDesc, const void *x,
                         const void *beta, void *dxDesc, void *dx);
#endif
#endif
