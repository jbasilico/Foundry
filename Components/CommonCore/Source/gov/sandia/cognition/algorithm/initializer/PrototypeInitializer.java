/*
 * File:            PrototypeInitializer.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.algorithm.initializer;

import gov.sandia.cognition.util.AbstractCloneableSerializable;
import gov.sandia.cognition.util.CloneableSerializable;
import gov.sandia.cognition.util.ObjectUtil;

/**
 * Implements an initializer that just clones a given prototype object. To
 * use this class the given object must have a valid implementation of the
 * clone method. It clones the given input object to store it and then creates
 * a new clone on each call to initialize.
 * 
 * @param   <ResultType>
 *      The type of object created by the initializer.
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class PrototypeInitializer<ResultType extends CloneableSerializable>
    extends AbstractCloneableSerializable
    implements AlgorithmInitializer<Object, ResultType>
{
    
    /** The prototype object to clone. */
    protected ResultType prototype;

    /**
     * Creates a new, empty {@link PrototypeInitializer}.
     */
    public PrototypeInitializer()
    {
        this((ResultType) null);
    }
    
    /**
     * Creates a new {@link PrototypeInitializer} with a copy of another
     * prototype initializer.
     * 
     * @param other 
     *      Other initializer to copy.
     */
    public PrototypeInitializer(
        final PrototypeInitializer<? extends ResultType> other)
    {
        this(other.getPrototype());
    }

    /**
     * Creates a new {@link PrototypeInitializer} with the given prototype.
     * 
     * @param   prototype 
     *      The prototype object that is cloned for each initialization.
     */
    public PrototypeInitializer(
        final ResultType prototype)
    {
        super();
        
        this.setPrototype(prototype);
    }
    
    @Override
    public PrototypeInitializer<ResultType> clone()
    {
        @SuppressWarnings("unchecked")
        final PrototypeInitializer<ResultType> result = 
            (PrototypeInitializer<ResultType>) super.clone();
        result.prototype = ObjectUtil.cloneSafe(this.prototype);
        return result;
    }
    
    @Override
    public ResultType createInitial(
        final Object data)
    {
        return ObjectUtil.cloneSafe(this.prototype);
    }

    /**
     * Gets the prototype object.
     * 
     * @return
     *      The prototype object that is cloned for each initialization.
     */
    public ResultType getPrototype()
    {
        return this.prototype;
    }

    /**
     * Sets the prototype object.
     * 
     * @param   prototype 
     *      The prototype object that is cloned for each initialization.
     */
    public void setPrototype(
        final ResultType prototype)
    {
        this.prototype = ObjectUtil.cloneSafe(prototype);
    }
    
}
