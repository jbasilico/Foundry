/*
 * File:            AlgorithmInitializer.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.algorithm.initializer;

/**
 * Interface for an initialization component for an algorithm. Given some
 * initialization context (for example, some data), it creates an initial 
 * starting point for the algorithm.
 * 
 * @param   <ContextType>
 *      The context information for doing initialization. Typically some data 
 *      but could also contain parameters.
 * @param   <ResultType>
 *      The type of object created by the initializer.
 * @author  Justin Basilico
 * @since   3.4.3
 */
public interface AlgorithmInitializer<ContextType, ResultType>
{
    /**
     * Creates the initial starting point for an algorithm given some input
     * data.
     * 
     * @param data
     *      The data to initialize with.
     * @return 
     *      The initial starting value for the algorithm.
     */
    public ResultType createInitial(
        final ContextType data);
}
